#!/usr/bin/env python
"""Score a directory-grafted sa arc-factored pipeline (see `seal_sa_arcfactored_bertvec.py`) on one
corpus, following `eval_sa_installed.py`'s exact recipe (read that file first -- this is its
directory-loading counterpart, needed because an installed WHEEL bundles its own copy of every
factory and importing `seg_code` too raises E004, while a directory-loaded arm needs `seg_code`
imported explicitly for `sa_compound`/`sud_arcfactored_parser`/the `sud.CompoundCorpus.v1` reader to
exist at all).

⚠ `sud.CompoundCorpus.v1`, NOT the stock DocBin/`spacy evaluate --gold-preproc` path: the arc-
factored decoder's encoder (frozen OR jointly-trained-per `--joint`, see `train_arcfactored.py`)
reads MORPH, which is `Compound=Yes` only if the tokeniser supplied it -- `spacy evaluate` builds
the predicted doc from gold tokens with no tokeniser run at all, so a plain gold-preproc eval scores
the model with that input feature deleted (confirmed directly: MORPH F crashes to ~39 without this
reader on a checkpoint that scores normally with it -- CLAUDE.md's own "Compound=Yes as an INPUT
feature" note, same trap).

⚠ `nlp.evaluate` returns NO dep_uas/dep_las for this arm (`ArcFactoredParser` defines no `.score`),
and does not complain -- computed by hand here, identically to `eval_sa_installed.py`.

    eval_sa_arcfactored_bertvec.py <grafted-dir> <test.spacy> [--out metrics.json] [--label LABEL]
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_code  # noqa: F401 -- registers sa_compound/sud_arcfactored_parser/sud.CompoundCorpus.v1/...
import spacy
from gold_tok_corpus import CompoundCorpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default=None, help="a tag for the printed line, e.g. 'vedic-dev'")
    a = ap.parse_args()

    nlp = spacy.load(a.model)
    tag = a.label or a.model
    print(f"{tag}  pipeline={nlp.pipe_names}  test={a.test}", flush=True)

    examples = list(CompoundCorpus(a.test, gold_preproc=True)(nlp))
    scores = nlp.evaluate(examples)
    out = {}
    for k in ("tag_acc", "pos_acc", "morph_acc", "lemma_acc", "sents_f"):
        v = scores.get(k)
        if isinstance(v, float):
            print("  %-10s %.4f" % (k, v))
            out[k] = v

    docs = []
    for eg in examples:
        d = eg.predicted.copy()
        for name, proc in nlp.pipeline:
            d = proc(d)
        docs.append(d)

    uas = las = n = 0
    for doc, eg in zip(docs, examples):
        ref = eg.reference
        if len(doc) != len(ref):
            continue
        for t, g in zip(doc, ref):
            if g.dep_ in ("", "-"):
                continue
            n += 1
            hit = (t.head.i - t.i) == (g.head.i - g.i)
            uas += hit
            las += hit and t.dep_.lower() == g.dep_.lower()
    dep_uas, dep_las = uas / max(n, 1), las / max(n, 1)
    print("  %-10s %.4f" % ("dep_uas", dep_uas))
    print("  %-10s %.4f" % ("dep_las", dep_las))
    print("  scored %d tokens over %d docs" % (n, len(docs)))
    out["dep_uas"], out["dep_las"], out["n_tokens"], out["n_docs"] = dep_uas, dep_las, n, len(docs)

    if a.out:
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
