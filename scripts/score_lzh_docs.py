#!/usr/bin/env python
"""Score a parser on WHOLE multi-sentence test documents with gold tokens (not one sentence per example).

`spacy evaluate --gold-preproc` splits each document into sentences (CLAUDE.md hazard 11), so it can only see
OVER-splitting inside a sentence; this scores the document as the sentencer meets it in deployment.
    score_lzh_docs.py MODEL TEST.spacy
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_code  # noqa: F401
import sud_tinybert_embed  # noqa: F401
import spacy
from spacy.scorer import Scorer
from spacy.tokens import Doc, DocBin
from spacy.training import Example

nlp = spacy.load(sys.argv[1])
gold = list(DocBin().from_disk(sys.argv[2]).get_docs(nlp.vocab))
mk = lambda g: Doc(nlp.vocab, words=[t.text for t in g], spaces=[bool(t.whitespace_) for t in g])
pred = list(nlp.pipe([mk(g) for g in gold], batch_size=16))
sc = Scorer.score_deps([Example(p, g) for p, g in zip(pred, gold)], "dep", getter=lambda t, a: getattr(t, a),
                        head_attr="head", dep_attr="dep", ignore_labels=("p", "punct"))
sc.update(Scorer.score_spans([Example(p, g) for p, g in zip(pred, gold)], "sents",
                             getter=lambda d, a: d.sents))
print("docs %d  UAS %.2f  LAS %.2f  SENT P %.2f R %.2f F %.2f" % (
    len(gold), 100 * sc["dep_uas"], 100 * sc["dep_las"], 100 * sc["sents_p"], 100 * sc["sents_r"], 100 * sc["sents_f"]))
