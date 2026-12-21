#!/usr/bin/env python
"""`sud.ArcFactoredParser.v1` -- the arc-factored (biaffine + Chu-Liu/Edmonds) decoder built and
measured all session in `train_arcfactored.py`, wrapped as an ORDINARY spaCy pipe component so a
trained checkpoint can actually ship in a wheel, rather than only being runnable as a standalone
research script via `analyse_arcfactored.py`. First release target: Sanskrit
(`docs/sanskrit.md`, "Which parser", has the comparison with the transition arm; the figure that
stood here was measured on starved inputs and is withdrawn).

WHY A NEW COMPONENT, NOT A DROP-IN REPLACEMENT OF `spacy.TransitionBasedParser.v2`. This decoder's
forward pass (JointBiaffine) and its decode step (`sud_cle.mst`, Chu-Liu/Edmonds over the WHOLE
doc) are hand-rolled numpy, not a thinc `Model` spaCy's own training/serialization plumbing already
knows how to walk -- so this component owns its OWN `to_disk`/`from_disk` rather than delegating to
`TrainablePipe`'s.

⚠ EVERYTHING THIS DECODER READS MUST BE SEALED INTO THE COMPONENT'S OWN SAVED BYTES, never a
repo-relative path -- CLAUDE.md hazard 4 ("a config path is a host path"), the exact defect that
made `lzh_sud_kyoto-0.3.0` die off the build host. `train_arcfactored.py`'s own LANGS table points
`lemvec_table` at `scripts/<lang>_lemmavec_96.npz` for BUILD-time convenience; `to_disk` here copies
that table's actual keys/vectors into the component's own directory, and `from_disk` never touches
the original path again.

⚠ CALLED ONCE PER `Doc`, WHATEVER IT CONTAINS -- there is no sentence-internal re-segmentation.
This matches the checkpoint's OWN training regime (`--presegment`: one gold SENTENCE per training
item) and, for sa specifically, the EXISTING deployed contract too: `training_sa_mp2_sub_s1` ships
with no senter/sentencizer at all, so a multi-sentence `Doc` was already being parsed as a single
span before this component existed. Feeding this decoder a whole multi-sentence document is
therefore not a new limitation introduced here, but it is also not something to rely on: callers
that need real multi-document throughput should segment upstream (a `sentencizer` pipe, or one
`nlp()` call per sentence) exactly as they would need to for accurate sub-sentence structure from
any parser.

⚠ MUST STAY IN SYNC with `train_arcfactored.py` (bucket functions, the `JointBiaffine` forward
pass) and `sud_joint_biaffine.py` (`JointBiaffine` itself) -- imported directly, not reimplemented,
specifically so there is only one copy of this logic to keep correct. Both ship as `--code`
alongside this file (see `package_sud.sh`'s per-arm `--code` list).
"""
import json
import pathlib
import sys

import numpy as np
from spacy.language import Language
from spacy.pipeline.dep_parser import parser_score
from spacy.tokens import Doc, Token

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sud_cle import mst  # noqa: E402
from sud_joint_biaffine import JointBiaffine  # noqa: E402
from sud_joint_reading import JointReading  # noqa: E402
from sud_morph_pair import MorphPair  # noqa: E402
import sa_clause_cues as _cc  # noqa: E402
import train_arcfactored as _tr  # noqa: E402

NEG = -1e4

# The decoder scores every (head, dependent, label) triple of what it is given, so memory and time are
# QUADRATIC in its length: one 12 000-character sa call took 7.5 GB and a minute (2026-12-20; CLAUDE.md
# hazard 10). Longer docs are decoded in consecutive spans of at most this many tokens. Training items
# are single sentences far shorter than this, so nothing the model was trained to read is affected.
MAX_SPAN = 300


def _spans(doc, limit=MAX_SPAN, marks=None):
    """Consecutive (start, end) covering `doc`, each <= limit tokens, cut after punctuation where the
    second half of the window has any and at the limit where it does not."""
    out, a, n = [], 0, len(doc)
    while n - a > limit:
        cut = next((i + 1 for i in range(a + limit - 1, a + limit // 2, -1)
                    if (marks[i] == 2 if marks else
                        not any(c.isalnum() for c in doc[i].text) and doc[i].text != "_")), a + limit)
        out.append((a, cut))
        a = cut
    out.append((a, n))
    return out

if not Token.has_extension("parse_conf"):
    # dict, defaulting to None — a caller can always ask; None means "not computed" (e.g. an
    # empty doc, or a component version that predates this). Per-inference only: never persisted
    # by to_disk/from_disk, exactly like `Token._.unsandhied` is a runtime write, not a weight.
    Token.set_extension("parse_conf", default=None)

if not Doc.has_extension("arc_scores"):
    # (n+1, n+1) float array of the decoder's arc scores, scores[h, d] with node 0 the virtual
    # root and NEG outside the window -- the matrix CLE ran on. Per-inference, not persisted.
    Doc.set_extension("arc_scores", default=None)


def _window_mask(n, k):
    m = np.zeros((n, n + 1), dtype=bool)
    m[:, 0] = True
    idx = np.arange(n)
    m[:, 1:] = np.abs(idx[:, None] - idx[None, :]) <= k
    np.fill_diagonal(m[:, 1:], False)
    return m


class ArcFactoredParser:
    """A trained checkpoint, sealed and self-contained. Construction (the factory below) always
    produces an EMPTY shell with no weights -- exactly `sud_lemmavec_embed.py`'s own
    construct-then-restore contract, since spaCy rebuilds a pipeline's components from the config
    BEFORE calling `from_disk` on each one. Only `from_disk` (or `initialize`, for a fresh
    from-scratch build during training) may raise on missing content; `__call__` on an empty shell
    is a programming error, not a runtime one worth guarding softly."""

    def __init__(self, vocab, name="arcfactored_parser", nlp=None):
        self.vocab = vocab
        self.nlp = nlp                  # only the joint reading model needs it: to reach the morphologizer
        self.name = name
        self.meta = None
        self.P = None
        self.encoder = None
        self.upstream = None
        self.morph_pair = None          # optional second scorer; None on checkpoints without one
        self.joint = None               # optional joint reading + tree model, instead of morph_pair

    @property
    def writes_morph(self):
        """clause_parser asks this: the parse may have changed POS and FEATS, so a re-parse must carry them."""
        return self.joint is not None

    @property
    def reads_marks(self):
        """clause_parser asks this: hand over the whole text with its marks instead of cutting at them."""
        return bool(self.meta and self.meta.get("marks"))

    def score(self, examples, **kwargs):
        """spaCy's own parser scorer. Without this `nlp.evaluate` omitted dep_uas/dep_las silently."""
        return parser_score(examples, **kwargs)

    def __call__(self, doc):
        if self.meta is None:
            raise ValueError(
                f"{self.name}: no checkpoint loaded (construction produces an empty shell; "
                f"call from_disk, or load the whole pipeline via spacy.load)")
        n = len(doc)
        if n == 0:
            return doc
        marks = None
        if self.meta.get("marks"):          # sa: editorial marks and clause cues, on a private copy
            marks = _cc.marks_of(doc)
            seen = doc.copy()
            seen.user_data["sa_marks"] = marks
            _cc.stamp(seen, self.meta.get("cues"))
            X = self.encoder.predict([seen])[0]
        else:
            X = self.encoder.predict([doc])[0]
        spans = _spans(doc, marks=marks)
        cand, picks = None, []
        if self.joint is not None:
            mo = self.nlp.get_pipe(self.meta.get("reading_pipe", "morphologizer"))
            cand = self.joint.candidates(doc, mo)
        if len(spans) == 1:
            heads, labels, conf = self._decode(X, doc, cand, picks, marks)
            doc._.arc_scores = self._last_arc_scores
        else:                               # arc_scores stays None: there is no whole-doc matrix
            heads, labels, conf = [], [], []
            for a, b in spans:
                h, lab, c = self._decode(X[a:b], doc[a:b], cand and tuple(x[a:b] for x in cand), picks,
                                         marks and marks[a:b])
                heads += [0 if x == 0 else int(x) + a for x in h]
                labels += lab
                for e in c:                 # alternative heads are doc indices, like the heads
                    for alt in e["alt_heads"]:
                        if alt["head"] != "ROOT":
                            alt["head"] += a
                conf += c
        for i, t in enumerate(doc):
            t.head = doc[i] if heads[i] == 0 else doc[heads[i] - 1]
            t.dep_ = labels[i]
            t._.parse_conf = conf[i]
        # Only now: the features above were read off the first reading of every token.
        for t, k in zip(doc, picks):
            if k >= 0:
                lab = mo.labels[k]
                t.pos = mo.cfg["labels_pos"].get(lab, 0)
                t.set_morph(mo.cfg["labels_morph"].get(lab, "") or "")
        return doc

    def _decode(self, X, doc, cand=None, picks=None, marks=None):
        """The JointBiaffine forward pass + CLE decode, reimplemented against the loaded weight
        dict (`doc` may be a Span: only iteration and len are used) -- MUST STAY IN SYNC with `sud_joint_biaffine.JointBiaffine.forward`/`decode_scores`
        and with `analyse_arcfactored.py`'s `predict_from_X_joint_label`, which this mirrors."""
        meta, P = self.meta, self.P
        n = X.shape[0]
        h = meta["hidden"]
        H = np.maximum(X @ P["Wh"] + P["bh"], 0)
        D = np.maximum(X @ P["Wd"] + P["bd"], 0)
        Hr = np.vstack([np.zeros((1, h), H.dtype), H])
        LH = np.maximum(X @ P["Lh"], 0)
        LD = np.maximum(X @ P["Ld"], 0)
        LHr = np.vstack([np.zeros((1, h), LH.dtype), LH])
        arc_raw = (Hr @ P["U"]) @ D.T + (P["u"] @ D.T)[None, :]
        bil = np.einsum("hg,lgk,dk->hdl", LHr, P["V"], LD, optimize=True)
        lin1 = LHr @ P["v"][:, :h].T
        lin2 = LD @ P["v"][:, h:].T
        label_raw = bil + lin1[:, None, :] + lin2[None, :, :] + P["cb"][None, None, :]
        bkt = _tr.dist_buckets(n, meta["window"])
        combined = arc_raw[:, :, None] + label_raw + P["dist"].T[bkt]
        if meta.get("agreement") and "agree" in P:
            combined = combined + P["agree"].T[_tr.agreement_buckets(doc, competition=bool(meta.get("competition")))]
        if meta.get("pos") and "pos" in P:
            combined = combined + P["pos"].T[_tr.pos_buckets(doc)]
        if meta.get("lemvec") and "lemvec" in P:
            lv = self._lemma_vecs(doc)
            combined = combined + (lv @ P["lemvec"].T)[:, None, :]
        if meta.get("bertvec") and "bertvec" in P:
            # HEAD-side, structurally identical to lemvec above but read from its OWN sealed table
            # (self._bertvec_idx/_bertvec_V, never self._lemvec_idx/_lemvec_V) -- a research channel
            # (docs/sanskrit-bert-channel.md), never part of any released sa arm.
            bv = self._bert_vecs(doc)
            combined = combined + (bv @ P["bertvec"].T)[:, None, :]
        if meta.get("morphhash") and "morphhash" in P:
            mh = _tr.morph_hash_buckets(doc)
            combined = combined + P["morphhash"].T[mh][None, :, :]
        if meta.get("feat_names"):
            for name in meta["feat_names"]:
                key = f"feat_{name}"
                if key not in P:
                    continue
                vocab_index = {tuple(v): i for i, v in enumerate(meta["feat_vocab"][name])}
                fb = _tr.feat_buckets(doc, name, vocab_index)
                combined = combined + P[key].T[fb][None, :, :]
        if meta.get("direction") and "direction" in P:
            combined = combined + P["direction"].T[_tr.direction_buckets(n, meta["window"])]
        if meta.get("marks"):               # same scatter term as `pron`, over the marks an arc crosses
            cbp = None
            if meta.get("clb") or meta.get("corr"):   # predicted boundaries (cbclf.py) in doc.user_data["sa_cbp"]; none given = none predicted
                cbp = _tr.agree_cands_like(doc, "sa_cbp")
                cbp = cbp if cbp is not None and len(cbp) == n - 1 else []
            combined = combined + P["pron"].T[_cc.pair_buckets(marks if marks is not None else _cc.marks_of(doc), cbp,
                                                               [t.lemma_ for t in doc] if meta.get("corr") else None,
                                                               bool(meta.get("clb")))]
        if meta.get("pron") and "pron" in P:
            combined = combined + P["pron"].T[_tr.preverbal_buckets(doc, meta["window"])]
        if meta.get("lemvec_dep") and "lemvec_dep" in P:
            lvd = self._lemma_vecs_dep(doc)
            combined = combined + (lvd @ P["lemvec_dep"].T)[None, :, :]
        if self.morph_pair is not None and self.morph_pair.scale:
            combined = combined + self.morph_pair.scale * self.morph_pair.logits(doc, meta["window"])
        if meta.get("cb_alpha"):            # predicted sentence boundaries (scripts/sa_joint/cbclf.py): an arc pays for each it crosses
            cb = _tr.agree_cands_like(doc, "sa_cb")
            if cb is not None and len(cb) == n - 1:
                cb = np.asarray(cb, dtype="float64")
                cb = np.where(cb >= meta.get("cb_floor", 0.0), cb, 0.0)   # only boundaries the classifier is sure of
                cum = np.concatenate([[0.0], np.cumsum(cb)])
                a_ = np.arange(n)
                lo = np.minimum(a_[:, None], a_[None, :]); hi = np.maximum(a_[:, None], a_[None, :])
                cross = cum[hi] - cum[lo]                 # [head token, dependent]
                combined = combined.copy()
                combined[1:] -= meta["cb_alpha"] * cross[:, :, None]
        if meta.get("cl_lambda") and getattr(self, "cl_table", None) is not None:
            # predicted CLAUSE boundaries (cbclf.py): each label scores the number of them its arc crosses,
            # log P(0/1/2/3+ | label) from train gold (scripts/sa_joint/cltable.py). Research only: not sealed.
            clb = _tr.agree_cands_like(doc, "sa_clb")
            if clb is not None and len(clb) == n - 1:
                cum = np.concatenate([[0.0], np.cumsum(np.asarray(clb, dtype="float64"))])
                a_ = np.arange(n)
                lo = np.minimum(a_[:, None], a_[None, :]); hi = np.maximum(a_[:, None], a_[None, :])
                x = np.minimum(cum[hi] - cum[lo], 3.0)                       # expected crossings [head token, dependent]
                k0 = np.floor(x).astype(int); fr = (x - k0)[:, :, None]; k1 = np.minimum(k0 + 1, 3)
                tab = self.cl_table.T                                         # (4, labels)
                combined = combined.copy()
                combined[1:] += meta["cl_lambda"] * ((1 - fr) * tab[k0] + fr * tab[k1])
        mask = _window_mask(n, meta["window"]).T
        combined = np.where(mask[:, :, None], combined, NEG)
        if cand is not None:
            ids, lp, index = cand
            more = self.joint.evidence_inputs(doc, index) if self.joint.evidence is not None else ()
            combined, pick = self.joint.decode(combined, ids, lp, meta["window"], *more)
            # the first reading is what the token already carries
            picks += [int(index[i, k]) if k else -1 for i, k in enumerate(pick)]
        S, chosen = combined.max(-1), combined.argmax(-1)
        Sq = np.full((n + 1, n + 1), NEG, dtype="float64")
        Sq[:, 1:] = S
        self._last_arc_scores = Sq
        if meta.get("root_penalty"):        # each root costs this much; tuned on single AND joined sentences
            Sq = Sq.copy()
            Sq[0, 1:] -= meta["root_penalty"]
        heads = mst(Sq)[1:]
        label_ids = chosen[heads, np.arange(n)]
        if meta.get("valency"):
            heads, label_ids, chosen = self._fill_slots(doc, combined, Sq, heads, label_ids, meta["valency"])
        conf = self._confidence(S, combined, mask, heads, label_ids)
        return heads, [meta["labels"][i] for i in label_ids], conf

    def _fill_slots(self, doc, combined, Sq, heads, label_ids, cfg):
        """Valency: a head has at most one dependent per slot -- subj, comp:obj, comp:pred, comp:aux, and comp:obl
        once per case (in sa train 0.0-0.3 % of heads have two; the decoder gave 5 % of dev verbs two subjects).
        Where a slot is filled twice the dependent with the higher score keeps it; the others lose that slot on
        that head (its labels are lowered by cfg["penalty"], or forbidden if it is null) and the tree is decoded
        again, up to cfg["rounds"] times. A displaced word may keep the head under another label or move."""
        labels = self.meta["labels"]
        single = cfg.get("slots", ["subj", "comp:obj", "comp:pred", "comp:aux"])
        base = [l.split("@")[0] for l in labels]
        cases = [",".join(t.morph.get("Case")) for t in doc]
        pen = cfg.get("penalty")
        combined = combined.copy()
        for _ in range(cfg.get("rounds", 5)):
            seen, moved = {}, False
            for d in range(len(heads)):
                b = base[label_ids[d]]
                if b in single:
                    key = (int(heads[d]), b)
                elif b == "comp:obl" and cfg.get("obl_by_case", True):
                    key = (int(heads[d]), b, cases[d])
                else:
                    continue
                if heads[d] == 0:
                    continue
                seen.setdefault(key, []).append(d)
            for key, ds in seen.items():
                if len(ds) < 2:
                    continue
                h = key[0]
                cols = [j for j, b in enumerate(base) if b == key[1]]

                def without(keep, c=combined):
                    c = c.copy()
                    for d in ds:
                        if d != keep:
                            c[h, d, cols] = NEG if pen is None else c[h, d, cols] - pen
                    return c
                if cfg.get("choose") == "tree":     # whichever keeper gives the best whole tree
                    best = None
                    for keep in ds:
                        c = without(keep)
                        hd, _, tot = self._redecode(c, Sq)
                        if best is None or tot > best[0]:
                            best = (tot, c)
                    combined = best[1]
                else:                               # the dependent with the best score for this slot
                    combined = without(max(ds, key=lambda d: combined[h, d, label_ids[d]]))
                moved = True
            if not moved:
                break
            heads, label_ids, _ = self._redecode(combined, Sq)
        return heads, label_ids, combined.argmax(-1)

    def _redecode(self, combined, Sq):
        """CLE over `combined` as _decode does it: (heads, label ids, total score of the tree with its root penalties)"""
        S, chosen = combined.max(-1), combined.argmax(-1)
        Sq2 = np.full_like(Sq, NEG)
        Sq2[:, 1:] = S
        if self.meta.get("root_penalty"):
            Sq2[0, 1:] -= self.meta["root_penalty"]
        heads = mst(Sq2)[1:]
        n = len(heads)
        return heads, chosen[heads, np.arange(n)], float(Sq2[heads, np.arange(1, n + 1)].sum())

    def _confidence(self, S, combined, mask, heads, label_ids):
        """Purely additive, per-inference bootstrap-confidence numbers -- computed from the SAME
        `S`/`combined`/`mask`/`heads`/`label_ids` the decode above already produced, so this can
        never change the chosen tree (heads/labels), only annotate it. One dict per token:
        - `head_margin`: gap between the chosen head's arc+label score and the next-best
          alternative head for this token (large = the decoder saw one clear winner).
        - `label_conf`: softmax probability of the chosen label, among labels for the chosen
          (head, dep) pair only (not renormalised over other heads).
        - `alt_heads`: up to 3 other head candidates (excluding the chosen one), ranked by `S`,
          restricted to candidates the window mask actually allowed -- masked-out slots sit at
          `NEG` and are never offered as an alternative.
        """
        n = S.shape[1]
        out = []
        for i in range(n):
            col = S[:, i]
            h = int(heads[i])
            chosen_val = float(col[h])
            col_excl = col.copy()
            col_excl[h] = -np.inf
            second = col_excl.max()
            head_margin = chosen_val - float(second) if np.isfinite(second) else float("inf")

            row = combined[h, i, :]
            row_max = row.max()
            probs = np.exp(row - row_max)
            probs /= probs.sum()
            label_conf = float(probs[label_ids[i]])

            valid = mask[:, i].copy()
            valid[h] = False
            order = np.argsort(-col_excl)
            alt_heads = []
            for j in order:
                if not valid[j]:
                    continue
                alt_heads.append({
                    "head": "ROOT" if j == 0 else int(j - 1),
                    "score": float(col[j]),
                })
                if len(alt_heads) == 3:
                    break

            out.append({
                "head_margin": head_margin,
                "label_conf": label_conf,
                "alt_heads": alt_heads,
            })
        return out

    # -- the two lemma-vector lookups read the SEALED table (self._lemvec_idx/_lemvec_V), never a
    # repo path -- see `to_disk`/`from_disk`.
    def _lemma_vecs(self, doc):
        dim = self._lemvec_V.shape[1]
        out = np.zeros((len(doc) + 1, dim), dtype="float32")
        for i, t in enumerate(doc):
            j = self._lemvec_idx.get(t.lemma_ or t.text)
            if j is not None:
                out[i + 1] = self._lemvec_V[j]
        return out

    def _lemma_vecs_dep(self, doc):
        dim = self._lemvec_V.shape[1]
        out = np.zeros((len(doc), dim), dtype="float32")
        for i, t in enumerate(doc):
            j = self._lemvec_idx.get(t.lemma_ or t.text)
            if j is not None:
                out[i] = self._lemvec_V[j]
        return out

    # -- the sa research bertvec channel reads its OWN sealed table (self._bertvec_idx/_bertvec_V),
    # kept separate from _lemvec_idx/_lemvec_V so a checkpoint can carry lemvec, bertvec, both or
    # neither independently -- see to_disk/from_disk.
    def _bert_vecs(self, doc):
        dim = self._bertvec_V.shape[1]
        out = np.zeros((len(doc) + 1, dim), dtype="float32")
        for i, t in enumerate(doc):
            j = self._bertvec_idx.get(t.lemma_ or t.text)
            if j is not None:
                out[i + 1] = self._bertvec_V[j]
        return out

    def to_disk(self, path, exclude=()):
        out = pathlib.Path(path)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "biaffine.npz", **{k: v for k, v in self.P.items()})
        (out / "encoder.bin").write_bytes(self.encoder.to_bytes())
        (out / "meta.json").write_text(json.dumps(self.meta, ensure_ascii=False, indent=1))
        if getattr(self, "_lemvec_idx", None) is not None:
            keys = [""] * len(self._lemvec_idx)
            for k, i in self._lemvec_idx.items():
                keys[i] = k
            np.savez_compressed(out / "lemvec.npz", keys=np.array(keys, dtype=object),
                                 vectors=self._lemvec_V)
        if getattr(self, "_bertvec_idx", None) is not None:
            keys = [""] * len(self._bertvec_idx)
            for k, i in self._bertvec_idx.items():
                keys[i] = k
            np.savez_compressed(out / "bertvec.npz", keys=np.array(keys, dtype=object),
                                 vectors=self._bertvec_V)
        if self.morph_pair is not None:
            self.morph_pair.to_disk(out / "morph_pair.npz")
        if self.joint is not None:
            self.joint.to_disk(out / "joint_reading.npz")

    def from_disk(self, path, exclude=()):
        inp = pathlib.Path(path)
        self.meta = json.loads((inp / "meta.json").read_text())
        self.P = dict(np.load(inp / "biaffine.npz"))
        self.upstream = self.meta.get("upstream", [])
        embed = _tr.build_joint_embed_from_meta(self.meta)
        from thinc.api import chain as _chain
        if self.meta.get("bilstm", True):
            from thinc.api import LSTM, with_padded
            enc = _chain(embed, with_padded(LSTM(96, 96, bi=True, depth=2)))
            enc.set_dim("nO", 96)
        else:
            from spacy.util import registry
            enc = _chain(embed, registry.architectures.get("spacy.MaxoutWindowEncoder.v2")(
                width=96, depth=4, window_size=1, maxout_pieces=3))
        probe = Doc(self.vocab, words=["x"])
        enc.initialize(X=[probe])
        enc.from_bytes((inp / "encoder.bin").read_bytes())
        self.encoder = enc
        lv_path = inp / "lemvec.npz"
        if lv_path.exists():
            d = np.load(lv_path, allow_pickle=True)
            keys = [str(k) for k in d["keys"]]
            self._lemvec_idx = {k: i for i, k in enumerate(keys)}
            self._lemvec_V = d["vectors"].astype("float32")
        else:
            self._lemvec_idx = self._lemvec_V = None
        bv_path = inp / "bertvec.npz"
        if bv_path.exists():
            d = np.load(bv_path, allow_pickle=True)
            keys = [str(k) for k in d["keys"]]
            self._bertvec_idx = {k: i for i, k in enumerate(keys)}
            self._bertvec_V = d["vectors"].astype("float32")
        else:
            self._bertvec_idx = self._bertvec_V = None
        # The meta says whether there must be one, so a lost file cannot pass as a model without it.
        mp_path = inp / "morph_pair.npz"
        self.morph_pair = MorphPair.from_disk(mp_path) if mp_path.exists() else None
        if self.meta.get("morph_pair") and self.morph_pair is None:
            raise ValueError(f"{self.name}: meta.json names a morph_pair scorer but {mp_path} is missing")
        if self.morph_pair is not None and self.morph_pair.labels != self.meta["labels"]:
            raise ValueError(f"{self.name}: morph_pair label order differs from that of the parser")
        jr_path = inp / "joint_reading.npz"
        self.joint = JointReading.from_disk(jr_path) if jr_path.exists() else None
        if self.meta.get("joint_reading") and self.joint is None:
            raise ValueError(f"{self.name}: meta.json names a joint reading model but {jr_path} is missing")
        if self.joint is not None and (self.joint.labels != self.meta["labels"] or self.morph_pair is not None):
            raise ValueError(f"{self.name}: joint reading model has another label order, or sits beside a morph_pair")
        return self


@Language.factory("sud_arcfactored_parser")
def make_arcfactored_parser(nlp, name):
    return ArcFactoredParser(nlp.vocab, name=name, nlp=nlp)
