#!/usr/bin/env python
"""Score a bare lzh parser (`[tok2vec, tagger, parser]`) on whole multi-sentence documents with GOLD tokens.

    score_bare_lzh.py MODEL CORPUS.spacy [CORPUS2.spacy ...]

The convention every lzh parser figure in this thread uses: the predicted doc is built from the gold words,
no forced sentence breaks, headline UAS/LAS exclude punctuation (spaCy's scorer), SENTS_F is the parser's
own segmentation. `spacy evaluate` without --gold-preproc is NOT this: it re-tokenises into single
characters and under-scores multi-character tokens (it read the fine-tuned teacher 1.3 LAS low).
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_code, sud_tinybert_embed  # noqa: E401,F401
import spacy
from spacy.tokens import Doc, DocBin
from spacy.training import Example

nlp = spacy.load(sys.argv[1])
for path in sys.argv[2:]:
    gold = list(DocBin().from_disk(path).get_docs(nlp.vocab))
    ex = []
    for g in gold:
        pd = Doc(nlp.vocab, words=[t.text for t in g], spaces=[bool(t.whitespace_) for t in g])
        for _, proc in nlp.pipeline:
            pd = proc(pd)
        ex.append(Example(pd, g))
    s = spacy.scorer.Scorer().score(ex)
    print(path.split("/")[-1][:40], {k: round(100 * s[k], 2) for k in ("dep_uas", "dep_las", "sents_f", "tag_acc")}, flush=True)
