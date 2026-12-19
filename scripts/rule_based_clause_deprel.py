#!/usr/bin/env python3
"""Rule-based (decision-list) classifier for the parataxis-vs-mod clause-pair distinction,
built the same way sent_join.py's `_join_dep` harvests its own table: per-value majority where
a cell clears a coverage threshold, falling through to a coarser rule otherwise. Evaluated with
the SAME 5-fold CV protocol as the random forest (analyze_lzh_analects_clause_features.py) for a
fair comparison -- the list is fit on each TRAIN fold only, never the full data, so this is a
genuine held-out number, not a training-set accuracy.

Rule order (each threshold min_n=5, i.e. a form/class needs >=5 train examples to earn its own
cell; anything under that falls through):
  1. dep_first_form, if it clears min_n in this fold  (曰, 以, 不, 雖, 必, 何, 君子, ...)
  2. dep_first_upos,  if it clears min_n in this fold  (NOUN/PRON/ADV -> mod; VERB/ADJ near 50/50)
  3. global majority class in this fold
"""
import json
from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import StratifiedKFold

MIN_N = 5


def fit(train):
    by_form = defaultdict(Counter)
    by_upos = defaultdict(Counter)
    global_c = Counter()
    for c in train:
        by_form[c["dep_first_form"]][c["deprel"]] += 1
        by_upos[c["dep_first_upos"]][c["deprel"]] += 1
        global_c[c["deprel"]] += 1
    form_rule = {f: cnt.most_common(1)[0][0] for f, cnt in by_form.items() if sum(cnt.values()) >= MIN_N}
    upos_rule = {u: cnt.most_common(1)[0][0] for u, cnt in by_upos.items() if sum(cnt.values()) >= MIN_N}
    default = global_c.most_common(1)[0][0]
    return form_rule, upos_rule, default


def predict_one(c, form_rule, upos_rule, default):
    if c["dep_first_form"] in form_rule:
        return form_rule[c["dep_first_form"]], "form"
    if c["dep_first_upos"] in upos_rule:
        return upos_rule[c["dep_first_upos"]], "upos"
    return default, "default"


def evaluate(data, label):
    y = np.array([1 if c["deprel"] == "parataxis" else 0 for c in data])
    idx = np.arange(len(data))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    accs = []
    branch_counts = Counter()
    for train_i, test_i in skf.split(idx, y):
        train = [data[i] for i in train_i]
        test = [data[i] for i in test_i]
        form_rule, upos_rule, default = fit(train)
        correct = 0
        for c in test:
            pred, branch = predict_one(c, form_rule, upos_rule, default)
            branch_counts[branch] += 1
            if pred == c["deprel"]:
                correct += 1
        accs.append(correct / len(test))
    accs = np.array(accs)
    print(f"{label}: {accs.mean()*100:.1f}% +/- {accs.std()*100:.1f}  "
          f"(per-fold: {[f'{a*100:.1f}' for a in accs]})")
    print(f"  branch usage across folds: {dict(branch_counts)}")
    maj = max(sum(1 for c in data if c['deprel']=='parataxis'), sum(1 for c in data if c['deprel']=='mod'))
    print(f"  majority-class baseline: {100*maj/len(data):.1f}%")


def main():
    d = json.load(open("gold/lzh_analects_clause_features.json"))
    print(f"n = {len(d)}")
    evaluate(d, "decision-list, FULL 442 (曰 included as its own rule)")
    print()
    d_no_yue = [c for c in d if c["dep_first_form"] != "曰"]
    evaluate(d_no_yue, "decision-list, 362 (曰 excluded, comparable to RF's 77.3%)")

    # show the final rule list fit on ALL data, for readability
    form_rule, upos_rule, default = fit(d)
    print("\nFinal rule list (fit on all 442, for inspection -- CV numbers above are the honest ones):")
    by_form = defaultdict(Counter)
    for c in d:
        by_form[c["dep_first_form"]][c["deprel"]] += 1
    for f, dep in sorted(form_rule.items(), key=lambda kv: -sum(by_form[kv[0]].values())):
        cnt = by_form[f]
        tot = sum(cnt.values())
        print(f"  form={f!r:>6} -> {dep:<10} (n={tot}, {100*cnt[dep]/tot:.1f}%)")
    print(f"  upos fallback: {upos_rule}")
    print(f"  default: {default}")


if __name__ == "__main__":
    main()
