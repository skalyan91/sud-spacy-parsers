#!/usr/bin/env python
"""Parse words-only silver docs with the en teacher and save them as a silver training corpus.

    teacher_label_en.py --model out/teacher/model-best --in silver/silver_words.spacy --out silver/silver_labelled.spacy [--gpu]
        [--gold-train corpus_en_gum_vnrulings7/...train....spacy] [--no-tag] [--require-agree]

Adapted from scripts/teacher_label_lzh.py. The docs are rebuilt from WORDS and SPACES only (the rule splitter's sentence starts
stored in the input are removed before parsing, so the teacher's segmentation is its own and the bare pipeline
[tok2vec, tagger, parser] sees exactly what the student sees at evaluation: whole 10-sentence docs, no forced breaks).
Docs holding a dep label absent from gold train are dropped and counted (error above --max-bad-docs, default 35 %: the bare parser emits spaCy's placeholder `dep` on ~0.1 % of tokens, which hits ~20 % of 10-sentence docs; dropping them biases silver towards easy docs, so READ the rate).
Saved: ORTH, SPACY, HEAD, DEP, SENT_START (the TEACHER's), and TAG unless --no-tag.

TAG. The teacher and the student train on the SAME corpus, so the teacher's tagger label set equals the student's (49 XPOS
values in vnrulings7 train) and a teacher TAG cannot be outside the student's label file (la's KeyError arose because la's
student label file was built from a different arm). This script nevertheless CHECKS: with --gold-train it asserts that every
teacher TAG and DEP occurs in gold train and drops the TAG column (with a warning) if not. The parser arm's tagger is
discarded at packaging (the shipped XPOS tagger is the separate warm-started one, docs/xpos.md), so TAG only shapes the
shared hash CNN while training; --no-tag removes it if you want the silver to be a pure parse signal.

SEGMENTATION AGREEMENT. Reports how often the teacher's sentence starts equal the rule splitter's (precision/recall of teacher
starts against rule starts) and the share of docs whose sentence count differs. Informational by default; --require-agree drops
docs with a differing count (do NOT use as the default: it selects the easy docs).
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
    ap.add_argument("--gold-train")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--no-tag", action="store_true")
    ap.add_argument("--require-agree", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-bad-docs", type=float, default=0.35, help="abort above this share of docs holding an unseen dep label (spaCy's placeholder `dep`)")
    a = ap.parse_args()

    import sud_tinybert_embed  # noqa: F401  (registers sud.TinyBertPlusHash.v1)
    import spacy
    from spacy.tokens import Doc, DocBin

    if a.gpu:
        spacy.require_gpu()
    nlp = spacy.load(a.model)
    print("pipeline:", nlp.pipe_names, flush=True)
    assert nlp.pipe_names == ["tok2vec", "tagger", "parser"], "teacher must be the bare three-component arm"
    src = list(DocBin().from_disk(a.inp).get_docs(nlp.vocab))
    rule_starts = [{t.i for t in d if t.is_sent_start} for d in src]
    fresh = [Doc(nlp.vocab, words=[t.text for t in d], spaces=[bool(t.whitespace_) for t in d]) for d in src]
    gold_tags = gold_deps = None
    if a.gold_train:
        g = list(DocBin().from_disk(a.gold_train).get_docs(nlp.vocab))
        gold_tags = {t.tag_ for d in g for t in d}
        gold_deps = {t.dep_ for d in g for t in d}

    out = DocBin(attrs=["ORTH", "SPACY", "HEAD", "DEP", "SENT_START"] + ([] if a.no_tag else ["TAG"]))
    n_tok = n_kept = n_dropped = tp = n_t = n_r = diff_docs = n_sent = n_bad_docs = 0
    deps, unk_tag, unk_dep = collections.Counter(), collections.Counter(), collections.Counter()
    docs = []
    for i, (d, rs) in enumerate(zip(nlp.pipe(fresh, batch_size=a.batch), rule_starts)):
        ts = {t.i for t in d if t.is_sent_start}
        n_t += len(ts); n_r += len(rs); tp += len(ts & rs)
        differs = len(ts) != len(rs)
        diff_docs += differs
        if differs and a.require_agree:
            n_dropped += 1
            continue
        if gold_tags is not None:
            bad = [t.dep_ for t in d if t.dep_ not in gold_deps]
            if bad:     # e.g. spaCy's placeholder `dep` on an unattached token: a label the student's label file has never seen
                unk_dep.update(bad); n_bad_docs += 1
                continue
            for t in d:
                if t.tag_ not in gold_tags: unk_tag[t.tag_] += 1
        docs.append(d)
        n_kept += 1; n_tok += len(d); n_sent += len(ts)
        deps.update(t.dep_ for t in d)
        if i % 2000 == 0:
            print(f"  parsed {i}/{len(fresh)} docs", flush=True)
    if unk_dep:
        print(f"{n_bad_docs} docs dropped for dep labels absent from gold train: {dict(unk_dep)}")
        if n_bad_docs > a.max_bad_docs * len(fresh):
            raise SystemExit("too many docs carry an unseen dep label (see --max-bad-docs); inspect before training students")
    if unk_tag:
        print("WARNING: tags absent from gold train", dict(unk_tag), "-> dropping TAG column")
        out = DocBin(attrs=["ORTH", "SPACY", "HEAD", "DEP", "SENT_START"])
    for d in docs:
        out.add(d)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_disk(a.out)
    P, R = tp / max(1, n_t), tp / max(1, n_r)
    print(f"wrote {a.out}: kept {n_kept}, dropped {n_dropped}, {n_tok} tokens, {n_sent} teacher sentences")
    print(f"teacher sentence starts vs rule splitter: P {100*P:.1f} R {100*R:.1f}; docs with a different sentence count: {100*diff_docs/len(fresh):.1f} %")
    print("top deps:", deps.most_common(10))


if __name__ == "__main__":
    main()
