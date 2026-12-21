"""Torch-free runtime of two sa networks trained in scripts/sa_joint/ (torch there, numpy here):

- `sa_tagger` (scripts/sa_joint/tagger.py): reads each sentence whole -- hashed NORM/FORM pieces, a character convolution, vidyut's
  candidate sets, the tokeniser's Compound flags and the editorial marks -> two-layer BiLSTM -> a softmax over readings
  (UPOS + FEATS) and one over lemma scripts. It overwrites POS, MORPH and LEMMA, and leaves the reading probabilities in
  doc.user_data["sa_probs"] for the parser's joint reading model, which reaches this pipe as its `reading_pipe`.
- `sa_clause_bounds` (scripts/sa_joint/cbclf.py): per gap between two words, P(none / clause / sentence boundary), from hashed
  NORM and LEMMA, the reading, Compound and the marks. Left in doc.user_data for the parser ("sa_cb" P(sentence), "sa_cbp"
  (P(clause), P(sentence))).

Both seal every weight into their own to_disk directory (weights.npz + meta.json) and refuse to load without it. Weights are
STORED as float16 when sealed that way (meta "dtype") and computed in float32. scripts/seal_sa_tagger.py converts the torch
checkpoints and refuses unless the numpy twin matches the torch net."""
import json
import pathlib
import zlib

import numpy as np
from spacy.language import Language
from spacy.tokens import Doc

# --- shared numpy pieces ---------------------------------------------------------------------------------------------


def _sig(x):
    return 0.5 * (np.tanh(0.5 * x) + 1.0)


def _lstm_dir(x, Wi, Wh, b, reverse):
    """one direction of a torch nn.LSTM layer over one sequence; gate order i, f, g, o"""
    n, H = x.shape[0], Wh.shape[1]
    G = x @ Wi.T + b
    h = np.zeros(H, "float32"); c = np.zeros(H, "float32"); out = np.zeros((n, H), "float32")
    for t in (range(n - 1, -1, -1) if reverse else range(n)):
        g = G[t] + Wh @ h
        i, f, gg, o = _sig(g[:H]), _sig(g[H:2 * H]), np.tanh(g[2 * H:3 * H]), _sig(g[3 * H:])
        c = f * c + i * gg; h = o * np.tanh(c); out[t] = h
    return out


def _bilstm(x, W, prefix, layers):
    for k in range(layers):
        f = _lstm_dir(x, W[f"{prefix}.weight_ih_l{k}"], W[f"{prefix}.weight_hh_l{k}"],
                      W[f"{prefix}.bias_ih_l{k}"] + W[f"{prefix}.bias_hh_l{k}"], False)
        r = _lstm_dir(x, W[f"{prefix}.weight_ih_l{k}_reverse"], W[f"{prefix}.weight_hh_l{k}_reverse"],
                      W[f"{prefix}.bias_ih_l{k}_reverse"] + W[f"{prefix}.bias_hh_l{k}_reverse"], True)
        x = np.concatenate([f, r], 1)
    return x


def _softmax(x):
    x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)


def _save(path, W, meta, fp16):
    p = pathlib.Path(path); p.mkdir(parents=True, exist_ok=True)
    meta = dict(meta, dtype="float16" if fp16 else "float32", keys=sorted(W))
    np.savez(p / "weights.npz", **{k: (v.astype("float16") if fp16 and v.dtype.kind == "f" else v) for k, v in W.items()})
    (p / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))


def _load(path, name):
    p = pathlib.Path(path)
    if not (p / "weights.npz").exists() or not (p / "meta.json").exists():
        raise ValueError(f"{name}: no sealed weights in {p} (weights.npz + meta.json); refusing to run without them")
    meta = json.loads((p / "meta.json").read_text())
    z = np.load(p / "weights.npz")
    if sorted(z.files) != meta["keys"]:
        raise ValueError(f"{name}: weights.npz holds other arrays than meta.json names")
    W = {k: (z[k].astype("float32") if z[k].dtype.kind == "f" else z[k]) for k in z.files}
    want = meta["dtype"]
    if any(z[k].dtype.kind == "f" and str(z[k].dtype) != want for k in z.files):
        raise ValueError(f"{name}: weights are not stored as the {want} meta.json declares")
    return W, meta


def compound_flags(doc):
    f = doc._.compound_flags if Doc.has_extension("compound_flags") else None
    if f is not None and len(f) == len(doc):
        return [bool(x) for x in f]
    return ["Compound=Yes" in str(t.morph) for t in doc]


def marks_of(doc):
    m = doc.user_data.get("sa_marks")
    return list(m) if m is not None and len(m) == len(doc) else [0] * len(doc)


# --- the tagger ------------------------------------------------------------------------------------------------------

AF = ["Case", "Number", "Gender", "Person"]
CL = 14
ROWS = 40000
SPEC = [("n", 0, 3), ("f", 0, 2), ("n", 5, 2), ("f", 4, 1), ("n", 3, 1)]


def _hsh(f, n):
    return [1 + zlib.crc32(f"{i}{c}{k}:{(n if c == 'n' else f)[-k:]}".encode()) % (ROWS - 1) for c, k, m in SPEC for i in range(m)]


def _analyser():
    """The ALREADY-LOADED analyser module if there is one. A wheel loads its bundled code under the package name
    (sa_sud_vedic_ufal_dcs.sud_analyser_embed); a plain `import sud_analyser_embed` beside it made a second copy, with its
    own vidyut dictionary in memory (+236 MB peak RSS, found 2026-12-21)."""
    import sys
    for k, m in list(sys.modules.items()):
        if k.rsplit(".", 1)[-1] == "sud_analyser_embed" and hasattr(m, "analyse"):
            return m
    import sud_analyser_embed as m
    return m


def _bits(w):
    A = _analyser(); analyse, DEFAULT_VALUES = A.analyse, A.DEFAULT_VALUES
    nb = sum(len(DEFAULT_VALUES[f]) + 1 for f in AF); v = np.zeros(nb, "float32"); g = analyse(w, DEFAULT_VALUES, AF); o = 0
    for f in AF:
        n = len(DEFAULT_VALUES[f])
        if g.get(f):
            v[[o + i for i in g[f]]] = 1
        else:
            v[o + n] = 1
        o += n + 1
    return v


def _mkid(m):
    p = [3] + list(m[:-1])
    return [4 * a + (b if i < len(m) - 1 else (3 if not b else b)) for i, (a, b) in enumerate(zip(p, m))]


def apply_script(n, s):
    return (n[:len(n) - s[0]] if s[0] else n) + s[1]


def spell(lab):
    p, *f = lab.split("|"); return "|".join(["POS=" + p] + [x for x in f if x])


class TaggerNet:
    """the numpy twin of tagger.Net, treebank output head only, eval mode"""

    def __init__(self, W, meta):
        self.W, self.meta = W, meta
        self.chars = {c: i + 2 for i, c in enumerate(meta["chars"])}
        self.labs, self.scr = meta["labs"], [tuple(s) for s in meta["scr"]]
        self._cache = {}

    def _enc(self, w):
        x = [self.chars.get(c, 1) for c in w[-CL:]]; return [0] * (CL - len(x)) + x

    def _word(self, f, n):
        k = (f, n)
        if k not in self._cache:
            if len(self._cache) > 200000:
                self._cache.clear()
            self._cache[k] = (self._enc(f) + self._enc(n), _hsh(f, n), _bits(n))
        return self._cache[k]

    def _charvec(self, ch):
        W = self.W; out = []
        for z in (ch[:, :CL], ch[:, CL:]):
            e = W["c.weight"][z].transpose(0, 2, 1) + W["pos"]              # (n, cd, CL)
            for j, k in enumerate((3, 5)):
                w, b = W[f"conv.{j}.weight"], W[f"conv.{j}.bias"]; p = k // 2
                ep = np.pad(e, ((0, 0), (0, 0), (p, p)))
                win = np.stack([ep[:, :, t:t + CL] for t in range(k)], -1)   # (n, cd, CL, k)
                y = np.einsum("nclk,ock->nol", win, w, optimize=True) + b[None, :, None]
                out.append(np.maximum(y, 0).max(2))
            out.append(np.maximum(e[:, :, -5:].reshape(len(e), -1) @ W["end.weight"].T + W["end.bias"], 0))
        return np.concatenate(out, 1)

    def __call__(self, form, norm, cpd, marks):
        W = self.W; n = len(form)
        items = [self._word(f, m) for f, m in zip(form, norm)]
        ch = np.array([x[0] for x in items]); h = np.array([x[1] for x in items]); b = np.array([x[2] for x in items])
        e = W["w.weight"][h]; g = []; i = 0
        for c, k, m in SPEC:
            g.append(e[:, i:i + m].sum(1)); i += m
        x = np.concatenate(g + [self._charvec(ch), b, W["cp.weight"][np.array([int(c) for c in cpd])], W["mk.weight"][np.array(_mkid(marks))]], 1)
        x = np.maximum(x @ W["inp.weight"].T + W["inp.bias"], 0)
        x = _bilstm(x.astype("float32"), W, "lstm", 2)
        y = np.maximum(x @ W["pre.weight"].T + W["pre.bias"], 0)
        r = (y @ W["fv.0.weight"].T + W["fv.0.bias"]) @ W["F"].T + y @ W["own.0.weight"].T + W["own.0.bias"]
        l = y @ W["lem.0.weight"].T + W["lem.0.bias"]
        return _softmax(r), _softmax(l)


class _Probs:
    def __init__(self, pipe):
        self.pipe = pipe

    def predict(self, docs):
        return [d.user_data["sa_probs"] for d in docs]


@Language.factory("sa_tagger", default_config={})
def make_sa_tagger(nlp, name):
    return SaTagger(nlp, name)


class SaTagger:
    """Overwrites POS, MORPH and LEMMA with the tagger's; reading probabilities in doc.user_data["sa_probs"]. Exposes
    `labels`, `cfg` and `model.predict` as a morphologizer does, which is what the parser's joint reading model reads."""
    writes_morph = True

    def __init__(self, nlp, name):
        self.name, self.net, self.labels, self.cfg = name, None, [], {}
        self.model = _Probs(self)

    def _setup(self, W, meta):
        from spacy.symbols import IDS
        self.net = TaggerNet(W, meta); self.labels = [spell(l) for l in self.net.labs]
        self.cfg = dict(labels_pos={}, labels_morph={})
        for k, l in zip(self.labels, self.net.labs):
            p, *f = l.split("|"); self.cfg["labels_pos"][k] = IDS[p]; self.cfg["labels_morph"][k] = "|".join(x for x in f if x)
        self._split = [(l.split("|")[0], "|".join(x for x in l.split("|")[1:] if x)) for l in self.net.labs]

    def __call__(self, doc):
        if self.net is None:
            raise ValueError(f"{self.name}: no weights loaded (call from_disk, or load the pipeline with spacy.load)")
        if len(doc) == 0:
            return doc
        p, q = self.net([t.text for t in doc], [t.norm_ for t in doc], compound_flags(doc), marks_of(doc))
        doc.user_data["sa_probs"] = p.astype("float64")
        for t, i, j in zip(doc, p.argmax(1), q.argmax(1)):
            pos, morph = self._split[i]; t.pos_ = pos; t.set_morph(morph)     # "" too: train_arcfactored.apply_tags and the harness both set it
            t.lemma_ = t.text if t.is_punct else (apply_script(t.norm_, self.net.scr[j]) or t.norm_)   # marks keep their own form
        return doc

    def to_disk(self, path, exclude=()):
        _save(path, self.net.W, self.net.meta, self.net.meta.get("fp16", True))

    def from_disk(self, path, exclude=()):
        W, meta = _load(path, self.name)
        if meta.get("kind") != "sa_tagger":
            raise ValueError(f"{self.name}: {path} holds weights of a {meta.get('kind')!r}, not of the sa tagger")
        self._setup(W, meta); return self

    def to_bytes(self, exclude=()):
        raise NotImplementedError("sa_tagger serialises to disk only")


# --- the clause-boundary classifier ----------------------------------------------------------------------------------

NB_CB = 60000
DROP = {"Shared", "Idiom", "InIdiom", "Reported", "Subject"}


def _hid(s, k):
    return zlib.crc32(f"{k}:{s}".encode()) % NB_CB


def reading_label(t):
    return t.pos_ + "|" + "|".join(f for f in str(t.morph).split("|") if f and f.split("=")[0] not in DROP)


class ClauseNet:
    def __init__(self, W, meta):
        self.W, self.meta, self.RV = W, meta, meta["RV"]

    def __call__(self, norm, lem, read, cpd, marks):
        W = self.W
        h = np.array([[_hid(x, 0), _hid(x, 1), _hid(x[-3:], 2), _hid(z, 3)] for x, z in zip(norm, lem)])
        r = np.array([self.RV.get(x, 0) for x in read])
        z = np.concatenate([W["e.weight"][h].reshape(len(norm), -1), W["r.weight"][r], W["c.weight"][np.array(cpd, int)],
                            W["m.weight"][np.array(marks)]], 1).astype("float32")
        x = _bilstm(z, W, "l", 2); a, b = x[:-1], x[1:]
        y = np.maximum(np.concatenate([a, b, a * b], 1) @ W["o.0.weight"].T + W["o.0.bias"], 0)
        return _softmax(y @ W["o.3.weight"].T + W["o.3.bias"])


@Language.factory("sa_clause_bounds", default_config={})
def make_sa_clause_bounds(nlp, name):
    return SaClauseBounds(nlp, name)


class SaClauseBounds:
    """Per gap P(none / clause / sentence boundary) -> doc.user_data["sa_cb"] (sentence), ["sa_clb"] (clause), ["sa_cbp"]
    (clause, sentence); read by the parser (meta "cb_alpha", "corr"). Runs after the tagger, whose readings it reads."""

    def __init__(self, nlp, name):
        self.name, self.net = name, None

    def __call__(self, doc):
        if self.net is None:
            raise ValueError(f"{self.name}: no weights loaded (call from_disk, or load the pipeline with spacy.load)")
        if len(doc) < 2:
            for k in ("sa_cb", "sa_clb", "sa_cbp"):
                doc.user_data[k] = []
            return doc
        p = self.net([t.norm_ for t in doc], [t.lemma_ for t in doc], [reading_label(t) for t in doc], compound_flags(doc), marks_of(doc))
        doc.user_data["sa_cb"] = [float(x) for x in p[:, 2]]; doc.user_data["sa_clb"] = [float(x) for x in p[:, 1]]
        doc.user_data["sa_cbp"] = [(float(a), float(b)) for a, b in p[:, 1:]]
        return doc

    def to_disk(self, path, exclude=()):
        _save(path, self.net.W, self.net.meta, self.net.meta.get("fp16", True))

    def from_disk(self, path, exclude=()):
        W, meta = _load(path, self.name)
        if meta.get("kind") != "sa_clause_bounds":
            raise ValueError(f"{self.name}: {path} holds weights of a {meta.get('kind')!r}, not of the clause-boundary classifier")
        self.net = ClauseNet(W, meta); return self

    def to_bytes(self, exclude=()):
        raise NotImplementedError("sa_clause_bounds serialises to disk only")
