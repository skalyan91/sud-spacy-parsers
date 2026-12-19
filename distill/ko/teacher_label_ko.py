#!/usr/bin/env python
"""Parse words-only one-sentence docs with the ko teacher and save them as a silver training corpus.

    MECAB_PATH=... teacher_label_ko.py --model out/teacher/model-best --in silver/silver_words.spacy \
        --out silver/silver_labelled.spacy [--gpu]

Adapted from scripts/teacher_label_lzh.py. Same: bare [tok2vec, tagger, parser], saved TAG/HEAD/DEP/SENT_START,
argmax parse as hard labels. Different: (1) the registrations come from scripts/lzh_siku_code.py (seg_code carries
sud.KoAnalyserEmbed.v1, so mecab-ko must be importable at LOAD time, not only at train time); (2) the student is
the single-sentence recipe, so a silver doc must stay ONE sentence: any doc the teacher parses into other than
exactly one root/sentence is dropped and counted rather than handed to the student as two fragments.
"""
import argparse
import collections
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    import seg_code, sud_tinybert_embed  # noqa: F401,E401
    import ko_analyser
    import spacy
    from spacy.tokens import DocBin

    print("analyser:", ko_analyser.backend_name(), flush=True)     # raises if absent: never label with a silent channel
    if a.gpu:
        spacy.require_gpu()
    nlp = spacy.load(a.model)
    print("pipeline:", nlp.pipe_names, flush=True)
    assert nlp.pipe_names == ["tok2vec", "tagger", "parser"], "teacher must be the bare three-component arm"
    docs = list(DocBin().from_disk(a.inp).get_docs(nlp.vocab))
    out = DocBin(attrs=["ORTH", "SPACY", "TAG", "HEAD", "DEP", "SENT_START"])
    kept = dropped = n_tok = 0
    deps = collections.Counter()
    for i, d in enumerate(nlp.pipe(docs, batch_size=a.batch)):
        n_root = sum(1 for t in d if t.head.i == t.i)
        if n_root != 1 or sum(1 for _ in d.sents) != 1:
            dropped += 1
            continue
        out.add(d)
        kept += 1
        n_tok += len(d)
        deps.update(t.dep_ for t in d)
        if i % 5000 == 0:
            print(f"  parsed {i}/{len(docs)} docs", flush=True)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_disk(a.out)
    print(f"wrote {a.out}: kept {kept}, dropped {dropped} (not exactly one root), {n_tok} tokens")
    print("top deps:", deps.most_common(8))


if __name__ == "__main__":
    main()
