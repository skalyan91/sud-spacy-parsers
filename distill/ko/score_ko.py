#!/usr/bin/env python
"""Score a bare ko parser (`[tok2vec, tagger, parser]`) the way every ko figure in this repo is scored:
gold tokens, ONE SENTENCE per example (spacy.Corpus gold_preproc reader), punctuation excluded from UAS/LAS.

    MECAB_PATH=... score_ko.py MODEL CORPUS.spacy [CORPUS2.spacy ...] [--train TRAIN.spacy] [--json OUT.json]

This replaces scripts/score_bare_lzh.py, which builds predicted docs from WHOLE multi-sentence docs: for ko that
would score a regime the single-sentence arm never trained on (it has no sentence boundary of its own; the
released pipeline puts a senter in front). Headline = spaCy's own Scorer (equals `spacy evaluate --gold-preproc`).
`--train` additionally splits UAS/LAS/TAG by whether the eojeol occurs in the training text (docs/korean.md:
34.5 % of test tokens are unseen, 29.6 LAS lower) - the slice silver text is meant to help.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import seg_code, sud_tinybert_embed  # noqa: E401,F401  (reader, KoAnalyserEmbed, TinyBertPlusHash)
import spacy
from spacy.scorer import Scorer
from spacy.tokens import DocBin
from spacy.training import Corpus, Example

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("corpora", nargs="+")
ap.add_argument("--train"); ap.add_argument("--json")
A = ap.parse_args()
model, paths, train_path, out_json = A.model, A.corpora, A.train, A.json
nlp = spacy.load(model)
seen = set()
if train_path:
    for d in DocBin().from_disk(train_path).get_docs(nlp.vocab):
        seen.update(t.text for t in d)
res = {}
for path in paths:
    exs, rows = [], []
    for ex in Corpus(path, gold_preproc=True)(nlp):
        pd = ex.predicted
        for _, proc in nlp.pipeline:
            if _ in ("tok2vec", "tagger", "parser"):
                pd = proc(pd)
        exs.append(Example(pd, ex.reference))
        ref = ex.reference
        for p, g in zip(pd, ref):
            if g.dep_ in ("punct", "p"):
                continue
            rows.append((g.text in seen, p.head.i == g.head.i, p.head.i == g.head.i and p.dep_ == g.dep_, p.tag_ == g.tag_))
    sc = Scorer().score(exs)
    r = {k: round(100 * sc[k], 2) for k in ("dep_uas", "dep_las", "tag_acc")}
    r["sentences"], r["tokens"] = len(exs), sum(len(e.reference) for e in exs)
    if train_path:
        for name, flag in (("seen", True), ("unseen", False)):
            sub = [x for x in rows if x[0] == flag]
            r[name] = dict(n=len(sub), uas=round(100 * sum(x[1] for x in sub) / len(sub), 2),
                           las=round(100 * sum(x[2] for x in sub) / len(sub), 2), tag=round(100 * sum(x[3] for x in sub) / len(sub), 2))
    res[pathlib.Path(path).name] = r
    print(pathlib.Path(path).name, json.dumps(r), flush=True)
if out_json:
    json.dump(res, open(out_json, "w"), indent=1)
