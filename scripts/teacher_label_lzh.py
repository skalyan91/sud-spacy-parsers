#!/usr/bin/env python
"""Parse words-only docs with the teacher and save them as a silver training corpus.

    teacher_label_lzh.py --model training_lzh_teacher_ft/model-best --in silver_lzh/silver_words.spacy \\
        --out silver_lzh/silver_labelled.spacy [--gpu]

The docs are whole multi-sentence documents with the segmenter's tokens, parsed exactly as the student is
evaluated (`[tok2vec, tagger, parser]`, no forced breaks). Saved: TAG, HEAD, DEP, SENT_START. The head
arcs are the teacher's argmax parse, not soft targets: the student sees them as ordinary gold.
"""
import argparse
import collections
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    import seg_code, sud_tinybert_embed  # noqa: F401,E401
    import spacy
    from spacy.tokens import DocBin

    if a.gpu:
        spacy.require_gpu()
    nlp = spacy.load(a.model)
    print("pipeline:", nlp.pipe_names, flush=True)
    docs = list(DocBin().from_disk(a.inp).get_docs(nlp.vocab))
    out = DocBin(attrs=["ORTH", "SPACY", "TAG", "HEAD", "DEP", "SENT_START"])
    n_tok = n_root = n_sent = 0
    deps = collections.Counter()
    for i, d in enumerate(nlp.pipe(docs, batch_size=a.batch)):
        out.add(d)
        n_tok += len(d)
        n_root += sum(1 for t in d if t.head.i == t.i)
        n_sent += sum(1 for _ in d.sents)
        deps.update(t.dep_ for t in d)
        if i % 1000 == 0:
            print(f"  parsed {i}/{len(docs)} docs", flush=True)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_disk(a.out)
    print(f"wrote {a.out}: {len(docs)} docs, {n_tok} tokens, {n_sent} sentences, {n_root} roots")
    print("top deps:", deps.most_common(8))


if __name__ == "__main__":
    main()
