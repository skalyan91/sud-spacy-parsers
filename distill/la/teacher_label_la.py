#!/usr/bin/env python
"""Parse words-only la silver docs with the TEACHER and save them as a silver training corpus.

    teacher_label_la.py --model out/teacher/model-best --in distill/la/silver/silver_words.spacy \\
        --out distill/la/silver/silver_labelled.spacy [--gpu] [--respect-source-breaks stripped]

The teacher pipeline is `[morphologizer, lemmatizer, tok2vec, tagger, parser]` and the docs are parsed exactly as the student is
evaluated: built from the words, no gold anything, the frozen morphologiser/lemmatiser annotating first, so the teacher reads the
SAME predicted lemmas and morphology the student will read (and not an oracle). What is saved: HEAD, DEP, SENT_START, LEMMA.
TAG is NOT saved: the lemvec arm's own tagger is a listener that is thrown away at packaging (the shipped tagger is grafted from
training_la_xposwarm, docs/latin.md), and a teacher tag outside the student's label file is a KeyError on the first batch (met in the
smoke test, 'CD'); a doc with no TAG simply gives the tagger no loss. MORPH and POS are NOT saved either, on purpose: the student's frozen morphologiser re-predicts them from the (augmented) surface form each
step, and an UNSET and an EMPTY MORPH are different inputs (CLAUDE.md), so a stored teacher MORPH is a hazard with no benefit.
LEMMA is kept only because the orthographic augmenter uses the lemma to decide glides (j/v) when it respells a word.

--respect-source-breaks: the silver docs hold the SOURCE sentence boundaries in SENT_START. `stripped` (default) imposes them on the
punctuation-free docs only (no teacher can find a boundary in text with none, and the gold regime there is PROIEL's: one verse per
sentence, no marks); `all` imposes them everywhere; `none` leaves every boundary to the teacher. spaCy's parser honours preset
`is_sent_start`.

Reports the share of sentences and arcs with a CROSSING arc in the teacher's output. Gold test is 37.4 % of sentences non-projective
(docs/latin.md) and the transition parser handles them through the pseudo-projective scheme (label `mod||subj`, lifted on output), so
teacher trees are NOT projective-only. If the teacher's rate is far below gold's, it is under-producing them (the lemvec student
emits 1 082 crossings against 2 726 gold) and the student will inherit that.
"""
import argparse
import collections
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--respect-source-breaks", choices=["none", "stripped", "all"], default="stripped")
    a = ap.parse_args()

    import la_teacher_code  # noqa: F401  (registers sud.AutoTransformerPlusHash.v1 and everything seg_code loads)
    import spacy
    from spacy.tokens import DocBin
    from la_common import nonproj_stats

    if a.gpu:
        spacy.require_gpu()
    nlp = spacy.load(a.model)
    print("pipeline:", nlp.pipe_names, flush=True)
    docs = list(DocBin().from_disk(a.inp).get_docs(nlp.vocab))
    n_imposed = 0
    for d in docs:
        stripped = not any(t.is_punct for t in d)
        if a.respect_source_breaks == "all" or (a.respect_source_breaks == "stripped" and stripped):
            starts = [bool(t.is_sent_start) for t in d]
            for t, s in zip(d, starts):
                t.is_sent_start = s          # (re)assert both True and False so the parser sees a fully preset doc
            n_imposed += 1
    print(f"source boundaries imposed on {n_imposed}/{len(docs)} docs", flush=True)
    out = DocBin(attrs=["ORTH", "SPACY", "HEAD", "DEP", "SENT_START", "LEMMA"])
    parsed, n_tok, n_root, deps = [], 0, 0, collections.Counter()
    for i, d in enumerate(nlp.pipe(docs, batch_size=a.batch)):
        d.has_unknown_spaces = False
        out.add(d)
        parsed.append(d)
        n_tok += len(d)
        n_root += sum(1 for t in d if t.head.i == t.i)
        deps.update(t.dep_ for t in d)
        if i % 500 == 0:
            print(f"  parsed {i}/{len(docs)} docs", flush=True)
    ns, nsx, na, nax = nonproj_stats(parsed)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_disk(a.out)
    print(f"wrote {a.out}: {len(docs)} docs, {n_tok} tokens, {ns} sentences, {n_root} roots")
    print(f"teacher non-projectivity: {100 * nsx / max(1, ns):.1f} % of sentences, {100 * nax / max(1, na):.2f} % of arcs "
          f"(gold test: 37.4 % of sentences, ~5 % of arcs)")
    print("top deps:", deps.most_common(10))
    print("udep share:", round(100 * sum(v for k, v in deps.items() if k.startswith("udep")) / n_tok, 2), "%")


if __name__ == "__main__":
    main()
