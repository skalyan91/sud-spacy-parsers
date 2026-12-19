#!/usr/bin/env python
"""The sa parser corpus with `udep` restored wherever no annotator and no audited rule decided it.

WHY (2026-12-20). `corpus_sa_mwt_rl2_norm_new` has no `udep` at all. Its labels came from three places the
file does not distinguish: rules, 3 718 decisions by qwen3:8b, and a (subtype x Case) table FITTED ON those
decisions that committed everything left over (`transfer_relabel_sa.py --rules`, UFAL included). The LLM called
67 % of bare instrumentals comp:obl; the annotators' own subtypes put 96 % of instrumentals in classes we
call mod. See docs/sanskrit.md, "Where mod and comp:obl come from".

    relabel_ext.py --lang sa --no-model --keep-subtype --out-suffix .relabeled_rules.conllu
    build_sa_udep_corpus.py

Only DEP changes, and only on tokens that are `udep*` in the treebank. Words and heads must match the CoNLL-U
token for token, or nothing is written.
"""
import collections
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_code  # noqa: E402,F401
import spacy  # noqa: E402
from spacy.tokens import DocBin  # noqa: E402

V, U = "assets_sa/SUD_Sanskrit-Vedic/sa_vedic-sud-", "assets_sa_ufal/SUD_Sanskrit-UFAL/sa_ufal_"
OLD, HOLD = "corpus_sa_mwt_rl2_norm_new", "corpus_sa_ufal_holdout_norm"
OUT, HOUT = "corpus_sa_mwt_rl3_norm", "corpus_sa_ufal_holdout_rl3_norm"
# (source .spacy, output .spacy, [(treebank CoNLL-U, relabelled CoNLL-U)]). UFAL never had subtypes or a
# Vedic-fitted rule of its own, so it keeps the treebank's labels.
JOBS = [(f"{OLD}/train.csl_mwt.spacy", f"{OUT}/train.csl_mwt.spacy",
         [(V + "train.conllu", V + "train.relabeled_rules.conllu"),
          (U + "train.csl_mwt.conllu", U + "train.csl_mwt.conllu")])]
JOBS += [(f"{OLD}/sa_vedic-sud-{s}.relabeled_ext.csl_mwt.spacy", f"{OUT}/sa_vedic-sud-{s}.csl_mwt.spacy",
          [(V + s + ".conllu", V + s + ".relabeled_rules.conllu")]) for s in ("dev", "test")]
JOBS += [(f"{HOLD}/sa_ufal_test.relabeled_ext.csl_mwt.spacy", f"{HOUT}/sa_ufal_test.csl_mwt.spacy",
          [(U + "test.csl_mwt.conllu", U + "test.csl_mwt.conllu")])]


def rows(path):
    sent = []
    for line in open(path, encoding="utf-8"):
        c = line.rstrip("\n").split("\t")
        if len(c) == 10 and c[0].isdigit():
            sent.append(c)
        elif not line.strip() and sent:
            yield sent
            sent = []
    if sent:
        yield sent


def main():
    nlp = spacy.blank("xx")
    done = []
    for src, out, pairs in JOBS:
        docs = list(DocBin(store_user_data=True).from_disk(src).get_docs(nlp.vocab))
        ref = [(o, n) for a, b in pairs for o, n in zip(rows(a), rows(b), strict=True)]
        sents = [s for d in docs for s in d.sents]
        if len(sents) != len(ref):
            raise SystemExit(f"{src}: {len(sents)} sentences, the CoNLL-U has {len(ref)}")
        stats, new = collections.Counter(), {id(d): [t.dep_ for t in d] for d in docs}
        for s, (orig, rel) in zip(sents, ref):
            if len(s) != len(orig):
                raise SystemExit(f"{src}: length differs at: {s.text}")
            for i, (t, o, n) in enumerate(zip(s, orig, rel)):
                if t.head.i - s.start != (i if o[6] == "0" else int(o[6]) - 1):
                    raise SystemExit(f"{src}: HEAD differs at {t.text!r} in: {s.text}")
                if not o[7].startswith("udep"):
                    if t.dep_.lower() != o[7].lower():
                        stats[f"KEPT, treebank says {o[7]}, corpus {t.dep_}"] += 1
                    continue
                stats["udep in the treebank"] += 1
                stats["label changed"] += t.dep_ != n[7]
                stats["now " + n[7].split("@")[0]] += 1
                new[id(s.doc)][t.i] = n[7]
        db = DocBin(store_user_data=True)
        for d in docs:
            before = [(t.text, t.norm_, t.pos_, t.lemma_, str(t.morph), t.head.i) for t in d]
            for t, lab in zip(d, new[id(d)]):
                t.dep_ = lab
            assert before == [(t.text, t.norm_, t.pos_, t.lemma_, str(t.morph), t.head.i) for t in d]
            db.add(d)
        done.append((out, db))
        print(out, dict(stats))
    for out, db in done:
        pathlib.Path(out).parent.mkdir(exist_ok=True)
        db.to_disk(out)


if __name__ == "__main__":
    main()
