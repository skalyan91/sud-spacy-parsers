#!/usr/bin/env python
"""UPOS / FEATS accuracy and the VERB<->NOUN confusions of one or more en_gum arms, on gold tokens.

    eval_en_gum_upos.py CORPUS.spacy ARM [ARM ...]     # ARM = a model directory (model-best is appended if present)

Headline pos_acc hides which way the errors go; the question this answers is how many gold verbs come out as nouns.
"""
import collections, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_code  # noqa: F401,E402
import spacy  # noqa: E402
from spacy.tokens import Doc, DocBin  # noqa: E402

corp, arms = sys.argv[1], sys.argv[2:]
for arm in arms:
    p = pathlib.Path(arm); p = p / "model-best" if (p / "model-best").exists() else p
    nlp = spacy.load(p)
    gold = list(DocBin().from_disk(corp).get_docs(nlp.vocab))
    n = pos = morph = gv = gn = 0; conf = collections.Counter()
    pred = nlp.pipe((Doc(nlp.vocab, words=[t.text for t in g], spaces=[bool(t.whitespace_) for t in g]) for g in gold), batch_size=32)
    for g, d in zip(gold, pred):
        for a, b in zip(g, d):
            n += 1; pos += a.pos_ == b.pos_; morph += str(a.morph) == str(b.morph)
            gv += a.pos_ == "VERB"; gn += a.pos_ == "NOUN"
            if a.pos_ != b.pos_: conf[(a.pos_, b.pos_)] += 1
    print(f"{arm}\tPOS {100*pos/n:.2f}\tFEATS {100*morph/n:.2f}\tVERB->NOUN {conf['VERB','NOUN']}/{gv}\t"
          f"NOUN->VERB {conf['NOUN','VERB']}/{gn}\tVERB->ADJ {conf['VERB','ADJ']}\tADJ->VERB {conf['ADJ','VERB']}", flush=True)
