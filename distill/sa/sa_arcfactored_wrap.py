#!/usr/bin/env python
"""Distillation hooks around scripts/train_arcfactored.py, which is imported UNEDITED.

The shipped sa parser is not a spaCy component: it is trained by that one 1 270-line script (hand-rolled
numpy gradients for the decoder, thinc for the encoder). The lzh protocol needs four things it cannot do on
its own; each is added here by patching names in the imported module, in this process only, so nothing in
`scripts/` changes and the shipped recipe stays byte-for-byte what it was.

  --corpus-train/--corpus-dev/--corpus-test PATH   point LANGS["sa"] at another .spacy (a gold+silver mix, or
                                                   a different corpus generation).
  --teacher MODEL                                  a Hugging Face encoder as an extra input of the encoder
                                                   (distill/sa/sa_teacher_embed.py); the BiLSTM, biaffine and
                                                   every bias channel stay exactly as shipped.
  --label OUT.spacy                                with train_arcfactored's own --eval-ckpt: instead of
                                                   scoring, WRITE the checkpoint's Chu-Liu/Edmonds trees for
                                                   the docs in --test-corpus, plus per-token confidence.
  --mix GOLD.spacy SILVER.spacy OUT.spacy          concatenate (optionally confidence-filtered) docs.

Everything after `--` goes to train_arcfactored.main() verbatim. Examples are in run_sa_distill.sh.

SELECTION. train_arcfactored picks the saved epoch by TEST LAS (`crit = las`); its `--dev-select` asserts
against every bias flag the release recipe uses, so it cannot be combined with the release recipe. The honest
way round, with no edit: pass the DEV corpus as `--test-corpus`. The loop then selects on dev, and the real
test set is scored afterwards from the saved checkpoint with `--eval-ckpt ... --test-corpus <test>`.
"""
import argparse
import copy
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "scripts"))   # training context: the repo's own scripts ARE meant to be importable
sys.path.insert(0, str(HERE))

import spacy  # noqa: E402
from spacy.tokens import Doc, DocBin  # noqa: E402

NEG = -1e9


def mix(gold, silver, out, conf_json=None, min_conf=0.0, repeat_gold=1):
    v = spacy.blank("xx").vocab
    g = list(DocBin().from_disk(gold).get_docs(v))
    s = list(DocBin().from_disk(silver).get_docs(v))
    if conf_json and min_conf > 0:
        conf = json.loads(pathlib.Path(conf_json).read_text())["sentence_min_conf"]
        assert len(conf) == len(s), (len(conf), len(s))
        s = [d for d, c in zip(s, conf) if c >= min_conf]
    db = DocBin(attrs=["ORTH", "SPACY", "MORPH", "LEMMA", "TAG", "POS", "HEAD", "DEP", "SENT_START"], store_user_data=False)
    for _ in range(repeat_gold):
        for d in g:
            db.add(d)
    for d in s:
        db.add(d)
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    db.to_disk(out)
    print(f"mix: gold {len(g)} x{repeat_gold} + silver {len(s)} -> {out}")


def dummy_star(src, dst):
    """Silver docs have words only; train_arcfactored's loop reads gold HEAD/DEP and `doc.sents`. Give each doc a
    one-sentence placeholder tree (token 0 = root, the rest hang off it). Scores printed against it are meaningless."""
    v = spacy.blank("xx").vocab
    db = DocBin(attrs=["ORTH", "SPACY", "HEAD", "DEP"])
    for d in DocBin().from_disk(src).get_docs(v):
        n = len(d)
        db.add(Doc(v, words=[t.text for t in d], spaces=[bool(t.whitespace_) for t in d],
                   heads=[0] * n, deps=["ROOT"] + ["dummy"] * (n - 1)))
    db.to_disk(dst)


def best_single_root(Sq):
    """Highest-scoring tree with exactly ONE token attached to the virtual root: try each token as the sole root
    (others' root arcs forbidden), keep the best by summed arc score. n is a verse line, so O(n) MSTs is cheap."""
    import train_arcfactored as T
    n = Sq.shape[0] - 1
    best, best_h = -np.inf, None
    for r in range(n):
        S2 = Sq.copy()
        S2[0, 1:] = NEG
        S2[0, 1 + r] = Sq[0, 1 + r]
        h = T.mst(S2)[1:]
        sc = float(sum(Sq[h[i], i + 1] for i in range(n)))
        if sc > best:
            best, best_h = sc, h
    return best_h


def main():
    ap = argparse.ArgumentParser(add_help=True, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-train"); ap.add_argument("--corpus-dev"); ap.add_argument("--corpus-test")
    ap.add_argument("--teacher", help="HF id or local path; adds sud.SaHFTok2Vec.v1 beside the shipped embed")
    ap.add_argument("--teacher-width", type=int, default=256)
    ap.add_argument("--teacher-freeze", action="store_true")
    ap.add_argument("--teacher-dropout", type=float, default=0.1)
    ap.add_argument("--teacher-roman", action="store_true", help="feed IAST as is (a model with a Latin vocabulary)")
    ap.add_argument("--label", metavar="OUT.spacy")
    ap.add_argument("--mix", nargs=3, metavar=("GOLD", "SILVER", "OUT"))
    ap.add_argument("--conf-json"); ap.add_argument("--min-conf", type=float, default=0.0)
    ap.add_argument("--repeat-gold", type=int, default=1)
    ap.add_argument("--multi-root", action="store_true",
                    help="label: keep Chu-Liu's forest (the shipped decoder's behaviour). Default is ONE root per "
                         "silver sentence, because the student trains per sentence (--presegment) on gold in which "
                         "every item has exactly one root. Measured on 300 DCS lines: the forest gives 2-3 roots "
                         "in 35 % of them, which `explode_sentences` would cut into fragments.")
    argv = sys.argv[1:]
    if "--" in argv:
        k = argv.index("--"); w, rest = argv[:k], argv[k + 1:]
    else:
        w, rest = argv, []
    a = ap.parse_args(w)
    if a.mix:
        return mix(*a.mix, conf_json=a.conf_json, min_conf=a.min_conf, repeat_gold=a.repeat_gold)

    import train_arcfactored as T
    cfg = T.LANGS["sa"]
    cfg["corpus"] = copy.deepcopy(cfg["corpus"])
    for split, p in (("train", a.corpus_train), ("dev", a.corpus_dev), ("test", a.corpus_test)):
        if p:
            cfg["corpus"][split] = p
    sidecar = {"corpus": cfg["corpus"], "teacher": a.teacher, "wrap_argv": argv}

    if a.teacher:
        import thinc.api
        import sa_teacher_embed as E
        orig_embed = T.build_joint_embed

        def build_with_hf(c):
            hf = E.SaHFTok2Vec(a.teacher, width=a.teacher_width, dropout=a.teacher_dropout,
                               freeze=a.teacher_freeze, deva=not a.teacher_roman)
            return E.with_hash(hf, orig_embed(c))
        T.build_joint_embed = build_with_hf
        # main() builds `LSTM(96, 96, ...)` with a hard-coded nI = 96 (the hash embed's width). The concatenated
        # input is wider, so let thinc infer nI at initialise(); nO (= 96, what the decoder reads) is untouched.
        _lstm = thinc.api.LSTM
        thinc.api.LSTM = lambda nO, nI=0, **kw: _lstm(nO, 0, **kw)

    rec = []
    tmp_test = None
    if a.label:
        if "--eval-ckpt" not in rest:
            sys.exit("--label needs train_arcfactored's --eval-ckpt (it labels with an already trained checkpoint)")
        ti = rest.index("--test-corpus")
        tmp_test = str(pathlib.Path(a.label).with_suffix(".dummytree.spacy"))
        dummy_star(rest[ti + 1], tmp_test)
        rest[ti + 1] = tmp_test
        _dec = T.JointBiaffine.decode_scores

        def recording(self, X, *args, **kw):
            S, ch = _dec(self, X, *args, **kw)
            rec.append((np.array(S), np.array(ch)))
            return S, ch
        T.JointBiaffine.decode_scores = recording

    sys.argv = ["train_arcfactored.py"] + rest
    T.main()

    save = rest[rest.index("--save") + 1] if "--save" in rest else None
    if save:
        pathlib.Path(save, "distill_sidecar.json").write_text(json.dumps(sidecar, indent=1, default=str))
    if a.label:
        ck = pathlib.Path(rest[rest.index("--eval-ckpt") + 1])
        labs = json.loads((ck / "meta.json").read_text())["labels"]
        v = spacy.blank("xx").vocab
        src = list(DocBin().from_disk(tmp_test).get_docs(v))
        if "--presegment" in rest:
            src = T.explode_sentences(src)
        assert len(src) == len(rec), f"{len(src)} docs but {len(rec)} decodes (is --presegment set the same way as training?)"
        db = DocBin(attrs=["ORTH", "SPACY", "HEAD", "DEP", "SENT_START"])
        conf, kept = [], 0
        for d, (S, ch) in zip(src, rec):
            n = len(d)
            Sq = np.full((n + 1, n + 1), NEG, dtype="float64")
            Sq[:, 1:] = S
            heads = best_single_root(Sq) if not a.multi_root else T.mst(Sq)[1:]
            pl = ch[heads, np.arange(n)]
            # confidence = softmax share of the winning head among all candidate heads of that dependent
            col = S - S.max(0, keepdims=True)
            p = np.exp(col) / np.exp(col).sum(0, keepdims=True)
            tc = p[heads, np.arange(n)]
            conf.append(float(tc.min()))
            abs_heads = [i if h == 0 else int(h) - 1 for i, h in enumerate(heads)]
            db.add(Doc(v, words=[t.text for t in d], spaces=[bool(t.whitespace_) for t in d],
                       heads=abs_heads, deps=[labs[int(x)] for x in pl]))
            kept += 1
        db.to_disk(a.label)
        pathlib.Path(a.label).with_suffix(".conf.json").write_text(json.dumps({"sentence_min_conf": conf}))
        print(f"label: wrote {kept} trees -> {a.label} (+ .conf.json, {np.mean(np.array(conf) >= 0.5):.1%} sentences with min token conf >= .5)")


if __name__ == "__main__":
    main()
