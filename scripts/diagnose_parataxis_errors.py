#!/usr/bin/env python3
"""Parser-level (not classifier-level) diagnostic: compare baseline_s0 vs refined_s0 predictions,
token by token, on the SAME matched baseline test set, restricted to parataxis-relevant tokens
(gold dep is parataxis, or either model predicts parataxis for that token). Splits into
baseline-right/refined-wrong and refined-right/baseline-wrong, and checks whether the
baseline-right/refined-wrong cases resemble constructions among the 2652 residue edges the refined
classifier actually merged as mod (or the 3877 it left/forced as parataxis) -- to test the
mechanistic hypothesis directly rather than just assert it."""
import json
import pathlib
import sys

import spacy
from spacy.tokens import Doc, DocBin

sys.path.insert(0, "scripts")
import seg_code  # noqa: F401  (registers lzh.CharTokenizer.v1 etc., matching --code scripts/seg_code.py)

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_pipeline(path):
    nlp = spacy.load(path)
    return nlp


def predict(nlp, ref_doc):
    words = [t.text for t in ref_doc]
    spaces = [bool(t.whitespace_) for t in ref_doc]
    pred = Doc(nlp.vocab, words=words, spaces=spaces)
    for name in ("tok2vec", "parser"):
        if name in nlp.pipe_names:
            pred = nlp.get_pipe(name)(pred)
    return pred


def main():
    base_path = ROOT / "training_lzh_crossunit_baseline_s0/model-best"
    ref_path = ROOT / "training_lzh_crossunit_refined_s0/model-best"
    print(f"loading {base_path}")
    nlp_base = load_pipeline(str(base_path))
    print(f"loading {ref_path}")
    nlp_ref = load_pipeline(str(ref_path))

    test_path = ROOT / "corpus_lzh_crossunit_exp/lzh_crossunit_variant_baseline_test.spacy"
    db = DocBin().from_disk(str(test_path))
    ref_docs = list(db.get_docs(nlp_base.vocab))
    print(f"{len(ref_docs)} reference documents, {sum(len(d) for d in ref_docs)} tokens")

    base_right_ref_wrong = []
    ref_right_base_wrong = []
    both_wrong = 0
    both_right = 0
    n_relevant = 0

    for doc_i, ref_doc in enumerate(ref_docs):
        pred_base = predict(nlp_base, ref_doc)
        pred_ref = predict(nlp_ref, ref_doc)
        text = ref_doc.text
        for i, (gt, bt, rt) in enumerate(zip(ref_doc, pred_base, pred_ref)):
            gold_dep, gold_head = gt.dep_, gt.head.i
            relevant = (gold_dep == "parataxis" or bt.dep_ == "parataxis" or rt.dep_ == "parataxis")
            if not relevant:
                continue
            n_relevant += 1
            base_correct = (bt.dep_ == gold_dep and bt.head.i == gold_head)
            ref_correct = (rt.dep_ == gold_dep and rt.head.i == gold_head)
            if base_correct and ref_correct:
                both_right += 1
                continue
            if not base_correct and not ref_correct:
                both_wrong += 1
                continue
            lo, hi = max(0, i - 8), min(len(ref_doc), i + 9)
            window = "".join(t.text for t in ref_doc[lo:hi])
            marked = "".join(
                (f"[{t.text}]" if k == i else t.text) for k, t in enumerate(ref_doc[lo:hi], start=lo)
            )
            rec = {
                "doc": doc_i, "tok_i": i, "token": gt.text,
                "gold_dep": gold_dep, "gold_head_form": ref_doc[gold_head].text if 0 <= gold_head < len(ref_doc) else "?",
                "base_pred": f"{bt.dep_}->{pred_base[bt.head.i].text if 0<=bt.head.i<len(pred_base) else '?'}",
                "ref_pred": f"{rt.dep_}->{pred_ref[rt.head.i].text if 0<=rt.head.i<len(pred_ref) else '?'}",
                "window": marked,
            }
            if base_correct and not ref_correct:
                base_right_ref_wrong.append(rec)
            else:
                ref_right_base_wrong.append(rec)

    print(f"\nparataxis-relevant tokens: {n_relevant}")
    print(f"both right: {both_right}  both wrong: {both_wrong}")
    print(f"baseline right, refined wrong: {len(base_right_ref_wrong)}")
    print(f"refined right, baseline wrong: {len(ref_right_base_wrong)}")

    # check against what the refined classifier actually did to residue
    flips = json.loads((ROOT / "gold/lzh_crossunit_direction_flips_disjoint.json").read_text(encoding="utf-8"))
    flip_texts = set()
    for f in flips:
        flip_texts.add(f["a_text"])
        flip_texts.add(f["b_text"])
    # also load the full residue set (both directions) if available, for the "left as parataxis" side
    print(f"\n{len(flips)} refined 'backward/mod' flip texts loaded for cross-reference")

    def matches_flip_vocab(window_text):
        return any(len(ft) >= 2 and ft in window_text for ft in flip_texts)

    print("\n=== BASELINE RIGHT, REFINED WRONG (up to 20) ===")
    for r in base_right_ref_wrong[:20]:
        hit = matches_flip_vocab(r["window"])
        print(f"  gold={r['gold_dep']}->{r['gold_head_form']}  base={r['base_pred']}  ref={r['ref_pred']}"
              f"  flip-vocab-overlap={hit}")
        print(f"    {r['window']}")

    print("\n=== REFINED RIGHT, BASELINE WRONG (up to 20) ===")
    for r in ref_right_base_wrong[:20]:
        print(f"  gold={r['gold_dep']}->{r['gold_head_form']}  base={r['base_pred']}  ref={r['ref_pred']}")
        print(f"    {r['window']}")

    n_overlap = sum(1 for r in base_right_ref_wrong if matches_flip_vocab(r["window"]))
    print(f"\nbaseline-right/refined-wrong cases whose local window shares text with a refined "
          f"backward/mod flip: {n_overlap}/{len(base_right_ref_wrong)}")

    out = {"base_right_ref_wrong": base_right_ref_wrong, "ref_right_base_wrong": ref_right_base_wrong}
    (ROOT / "gold/lzh_parataxis_parser_diagnosis.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nwrote gold/lzh_parataxis_parser_diagnosis.json")


if __name__ == "__main__":
    main()
