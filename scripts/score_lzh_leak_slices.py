#!/usr/bin/env python
"""UAS/LAS on whole test documents, split by whether each gold sentence occurs in the student's corpus.

A sentence is LEAKED if its characters (punctuation and spaces removed) are a substring of the distillation
corpus with the same removal -- the student was trained on that text, so on those sentences its encoder has
effectively seen the answer's input. The NOT-LEAKED slice is the fair test of a distilled encoder.
    score_lzh_leak_slices.py CORPUS.txt TEST.spacy MODEL [MODEL ...]
"""
import sys, pathlib, unicodedata, json, os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_code  # noqa: F401
import sud_tinybert_embed  # noqa: F401
import spacy
from spacy.tokens import Doc, DocBin

corpus, test, *models = sys.argv[1:]
keep = lambda s: "".join(c for c in s if unicodedata.category(c)[0] in "LMN")
vocab = spacy.load(models[0]).vocab
gold = list(DocBin().from_disk(test).get_docs(vocab))
blob = "\n".join(keep(l) for l in open(corpus, encoding="utf-8"))
flags = []  # per doc: list of (start, end, leaked)
for g in gold:
    fl = []
    for s in g.sents:
        txt = keep("".join(t.text for t in s))
        fl.append((s.start, s.end, len(txt) >= 6 and txt in blob))
    flags.append(fl)
n_s = sum(len(f) for f in flags); n_l = sum(x[2] for f in flags for x in f)
print("gold sentences %d, leaked %d (%.1f%%)" % (n_s, n_l, 100 * n_l / n_s))
for m in models:
    nlp = spacy.load(m)
    mk = lambda g: Doc(nlp.vocab, words=[t.text for t in g], spaces=[bool(t.whitespace_) for t in g])
    pred = list(nlp.pipe([mk(g) for g in gold], batch_size=16))
    acc = {True: [0, 0, 0], False: [0, 0, 0]}  # n, head ok, head+label ok
    for p, g, fl in zip(pred, gold, flags):
        for a, b, leaked in fl:
            for i in range(a, b):
                if g[i].dep_ in ("punct", "p"):
                    continue
                x = acc[leaked]; x[0] += 1
                ok = p[i].head.i == g[i].head.i
                x[1] += ok; x[2] += ok and p[i].dep_ == g[i].dep_
    print(os.path.basename(m.rstrip("/")) if "model-best" not in m else m.split("/")[-2],
          " | ".join("%s n=%d UAS %.2f LAS %.2f" % (("LEAKED  " if k else "UNSEEN  "), v[0], 100 * v[1] / v[0], 100 * v[2] / v[0])
                     for k, v in sorted(acc.items(), reverse=True)))
