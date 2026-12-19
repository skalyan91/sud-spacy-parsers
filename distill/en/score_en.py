#!/usr/bin/env python
"""Score a bare en parser (`[tok2vec, tagger, parser]`) on whole multi-sentence docs, two conventions.

    score_en.py MODEL CORPUS.spacy [CORPUS2.spacy ...] [--json OUT.json]

  gold  (the DECISION metric): the predicted doc is built from the gold words and spaces, no forced sentence breaks (the parser
        segments the 10-sentence doc itself), UAS/LAS exclude punctuation (spaCy's scorer ignores `punct`). Same convention as
        scripts/score_bare_lzh.py; equals `spacy evaluate --gold-preproc` except that gold-preproc would split into single sentences.
  raw   (reported beside it): the doc is re-tokenised from the gold text with the rule tokeniser and the parser segments it; spaCy
        aligns predicted to gold tokens (what `spacy evaluate` does without --gold-preproc). This is the regime users meet; the shipped
        0.3.1 wheel reads 83.66 raw / 85.65 gold-preproc on the vnrulings6 test set.
WHY BOTH. English needs no gold_preproc (spacing matches) so the raw figure is honest, but it mixes tokenisation errors into the
comparison and a teacher's headroom is a parser statement; the gold-token figure isolates the parser. The silver was tokenised
by the rule tokeniser, so a gain that shows on gold tokens and vanishes raw would say the students are fitting gold-token artefacts.
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import sud_tinybert_embed  # noqa: E402,F401
import spacy  # noqa: E402
from spacy.scorer import Scorer  # noqa: E402
from spacy.tokens import Doc, DocBin  # noqa: E402
from spacy.training import Example  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("corpora", nargs="+"); ap.add_argument("--json")
A = ap.parse_args()
nlp = spacy.load(A.model)
res = {}
for path in A.corpora:
    gold = list(DocBin().from_disk(path).get_docs(nlp.vocab))
    row = {}
    for mode in ("gold", "raw"):
        ex = []
        for g in gold:
            pd = (Doc(nlp.vocab, words=[t.text for t in g], spaces=[bool(t.whitespace_) for t in g]) if mode == "gold"
                  else nlp.make_doc(g.text))
            for name, proc in nlp.pipeline:
                pd = proc(pd)
            ex.append(Example(pd, g))
        s = Scorer().score(ex)
        row[mode] = {k: round(100 * s[k], 2) for k in ("dep_uas", "dep_las", "sents_f", "tag_acc")}
    res[pathlib.Path(path).name] = row
    print(pathlib.Path(path).name[:40], json.dumps(row), flush=True)
if A.json:
    json.dump(res, open(A.json, "w"), indent=1)
