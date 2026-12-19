#!/usr/bin/env python
"""Rewrite the lzh Kyoto corpora so a sentence-final mark ALWAYS ends a sentence.

The treebank's punctuation is restored from kanripo, whose 。 is sometimes only a pause (周同姓者。曰魯):
about 9 % of final marks in test (6 % in train) have no sentence start after them. Under the stated
convention that a user writes a period only at the end of a sentence, those marks are commas.

A final-mark run (。！？ and repeats, then any closing quotes/brackets) followed by NO gold sentence start
is rewritten to ， (tag/lemma/norm taken from the corpus's own comma). Nothing else changes: heads, labels,
tags, morphology, sentence starts and spacing are carried over, and --check verifies that by round trip.

    pausefix_lzh.py [--src corpus_lzh_trad] [--out corpus_lzh_trad_pf]
"""
import argparse, collections, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import spacy
from spacy.tokens import Doc, DocBin
from train_arcfactored import barrier_segments, _FINAL, _CLOSERS

SUF = "relabeled_ext.udep_ruled.punct.rulemerged.spacy"
COMMA = dict(tag="s,記号,読点,*", lemma="，", norm=",")


def fix(doc, stats):
    sg = barrier_segments(doc)
    gs = {s.start for s in doc.sents}
    change = set()
    for i in range(1, len(doc)):
        if sg[i] != sg[i - 1] and i not in gs:
            j = i - 1
            while j >= 0 and doc[j].text in _CLOSERS and doc[j].text not in _FINAL:
                j -= 1
            while j >= 0 and doc[j].text in _FINAL:
                change.add(j); j -= 1
    for j in change:
        stats[doc[j].text] += 1
    return change


def rebuild(doc, change):
    n = len(doc)
    new = Doc(doc.vocab, words=["，" if i in change else t.text for i, t in enumerate(doc)],
              spaces=[bool(t.whitespace_) for t in doc],
              tags=[COMMA["tag"] if i in change else t.tag_ for i, t in enumerate(doc)],
              pos=[t.pos_ for t in doc], morphs=[str(t.morph) for t in doc],
              lemmas=[COMMA["lemma"] if i in change else t.lemma_ for i, t in enumerate(doc)],
              heads=[t.head.i for t in doc], deps=[t.dep_ for t in doc],
              sent_starts=[bool(t.is_sent_start) for t in doc])
    for i, t in enumerate(doc):
        new[i].norm_ = COMMA["norm"] if i in change else t.norm_
    return new


def same(a, b, change):
    return all((x.text, x.tag_, x.pos_, x.lemma_, str(x.morph), x.norm_, x.head.i, x.dep_, x.is_sent_start,
                x.whitespace_) == (y.text, y.tag_, y.pos_, y.lemma_, str(y.morph), y.norm_, y.head.i, y.dep_,
                                   y.is_sent_start, y.whitespace_)
               for i, (x, y) in enumerate(zip(a, b)) if i not in change)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="corpus_lzh_trad"); ap.add_argument("--out", default="corpus_lzh_trad_pf")
    a = ap.parse_args()
    nlp = spacy.blank("xx"); out = pathlib.Path(a.out); out.mkdir(exist_ok=True)
    for sp in ("train", "dev", "test"):
        docs = list(DocBin().from_disk(f"{a.src}/lzh_kyoto-sud-{sp}.{SUF}").get_docs(nlp.vocab))
        stats = collections.Counter(); db = DocBin(attrs=list(DocBin().from_disk(
            f"{a.src}/lzh_kyoto-sud-{sp}.{SUF}").attrs), store_user_data=False); bad = marks = 0
        for d in docs:
            ch = fix(d, stats); nd = rebuild(d, ch)
            if not same(d, nd, ch) or [s.start for s in d.sents] != [s.start for s in nd.sents]:
                bad += 1
            marks += sum(t.text in _FINAL for t in d); db.add(nd)
        db.to_disk(out / f"lzh_kyoto-sud-{sp}.{SUF}")
        print(f"{sp}: {len(docs)} docs, {sum(stats.values())} of {marks} final marks -> ，  {dict(stats)}  "
              f"round-trip mismatches: {bad}")
