#!/usr/bin/env python
"""Score a bare la parser (`[morphologizer, lemmatizer, tok2vec, tagger, parser]`) on whole multi-sentence documents, GOLD tokens.

    score_bare_la.py MODEL CORPUS.spacy [CORPUS2.spacy ...]

Same convention as scripts/score_bare_lzh.py: the predicted doc is built from the gold WORDS, every pipe of the model runs on it
in order (so the frozen morphologiser and lemmatiser annotate and the parser reads THEIR predictions, as at inference), no forced
sentence breaks, punctuation excluded from UAS/LAS (spaCy's scorer ignores `punct`). Prints headline UAS/LAS/SENTS_F/TAG and LAS split
by whether the gold sentence contains a crossing arc (docs/latin.md: 63 % of attachment errors sit in such sentences).
`spacy evaluate --gold-preproc` is NOT this: it splits to single sentences and hides the sentence-boundary behaviour.
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import la_teacher_code  # noqa: E402,F401  (superset of seg_code)
import spacy  # noqa: E402
from spacy.tokens import Doc, DocBin  # noqa: E402
from spacy.training import Example  # noqa: E402
from la_common import crossing_arcs  # noqa: E402

nlp = spacy.load(sys.argv[1])
for path in sys.argv[2:]:
    gold = list(DocBin().from_disk(path).get_docs(nlp.vocab))
    ex, np_ex = [], []
    for g in gold:
        pd = Doc(nlp.vocab, words=[t.text for t in g], spaces=[bool(t.whitespace_) for t in g])
        for _, proc in nlp.pipeline:
            pd = proc(pd)
        ex.append(Example(pd, g))
    sc = spacy.scorer.Scorer().score(ex)
    row = {k: round(100 * sc[k], 2) for k in ("dep_uas", "dep_las", "sents_f", "tag_acc")}
    # LAS in sentences with / without a gold crossing arc, on the token level (gold sentences; heads compared by index)
    hit = {"np": [0, 0], "proj": [0, 0]}
    for e in ex:
        g, p = e.reference, e.predicted
        if len(g) != len(p):
            continue
        for s in g.sents:
            key = "np" if crossing_arcs(s)[0] else "proj"
            for t in s:
                if t.dep_ == "punct":
                    continue
                hit[key][1] += 1
                hit[key][0] += int(p[t.i].head.i == t.head.i and p[t.i].dep_ == t.dep_)
    row["las_nonproj_sents"] = round(100 * hit["np"][0] / max(1, hit["np"][1]), 2)
    row["las_proj_sents"] = round(100 * hit["proj"][0] / max(1, hit["proj"][1]), 2)
    print(path.split("/")[-1][:48], json.dumps(row), flush=True)
