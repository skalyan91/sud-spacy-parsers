#!/usr/bin/env python3
"""Within-language formal-feature check for the parataxis-vs-mod distinction on
verb/adj-headed clause pairs in the Analects (KR1h0004) portion of the lzh gold SUD
trees. No translation, no LLM -- features are read straight off the gold trees.
Fits a random forest under stratified k-fold CV and reports honest held-out accuracy
plus feature importances. Companion to scripts/build_lzh_analects_candidates.py."""
import re, json, pathlib
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
SENT_ID_RE = re.compile(r"^KR1h0004_(\d+)_par(\d+)_(\d+)-(\d+)(?:#(\d+))?$")

NEG_FORMS = {"不", "弗", "未", "毋", "勿", "非", "無", "莫"}
FINAL_PARTICLES = {"也", "矣", "焉", "乎", "哉", "與", "邪"}


def read_conllu_analects(path):
    cur_id, cur_rows = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("# sent_id"):
                cur_id = line.split("=", 1)[1].strip()
            elif not line.strip():
                if cur_id and cur_id.startswith("KR1h0004") and "_title" not in cur_id:
                    if SENT_ID_RE.match(cur_id):
                        yield (cur_id, cur_rows)
                cur_id, cur_rows = None, []
            elif not line.startswith("#"):
                f_ = line.split("\t")
                if "-" in f_[0] or "." in f_[0]:
                    continue
                cur_rows.append(f_)
    if cur_id and cur_id.startswith("KR1h0004") and "_title" not in cur_id:
        if SENT_ID_RE.match(cur_id):
            yield (cur_id, cur_rows)


def subtree_ids(rows, root_id):
    children = {}
    for r in rows:
        children.setdefault(r[6], []).append(r[0])
    span = set()
    stack = [root_id]
    while stack:
        t = stack.pop()
        if t in span:
            continue
        span.add(t)
        stack.extend(children.get(t, []))
    return sorted(span, key=lambda x: int(x))


def clause_features(rows, root_id, by_id):
    ids = subtree_ids(rows, root_id)
    toks = [by_id[i] for i in ids]
    real = [t for t in toks if t[3] != "PUNCT"]
    first = real[0] if real else toks[0]
    # direct children of root_id specifically that are subjects
    direct_subj = any(t[6] == root_id and t[7] in ("subj", "subj@pass") for t in toks)
    has_neg = any(t[1] in NEG_FORMS for t in toks)
    has_coverb = any(t[3] == "ADP" for t in toks)
    ends_final_particle = toks[-1][1] in FINAL_PARTICLES if toks else False
    return {
        "first_upos": first[3],
        "first_form": first[1],
        "len": len(toks),
        "direct_subj": direct_subj,
        "has_neg": has_neg,
        "has_coverb": has_coverb,
        "ends_final_particle": ends_final_particle,
    }


def find_candidates(sent_id, rows):
    by_id = {r[0]: r for r in rows}
    out = []
    for r in rows:
        tid, up, head, deprel = r[0], r[3], r[6], r[7]
        if head == "0" or head not in by_id:
            continue
        head_up = by_id[head][3]
        if up in ("VERB", "ADJ") and head_up in ("VERB", "ADJ") and deprel in ("parataxis", "mod"):
            dep_f = clause_features(rows, tid, by_id)
            head_f = clause_features(rows, head, by_id)
            head_dep_dist = abs(int(tid) - int(head))
            out.append({
                "sent_id": sent_id,
                "deprel": deprel,
                "dep_first_upos": dep_f["first_upos"],
                "dep_first_form": dep_f["first_form"],
                "dep_len": dep_f["len"],
                "dep_has_subj": dep_f["direct_subj"],
                "dep_has_neg": dep_f["has_neg"],
                "dep_has_coverb": dep_f["has_coverb"],
                "head_len": head_f["len"],
                "head_has_subj": head_f["direct_subj"],
                "head_ends_final_particle": head_f["ends_final_particle"],
                "head_dep_token_distance": head_dep_dist,
            })
    return out


def main():
    splits = ["train", "dev", "test"]
    suffix = "relabeled_ext.udep_ruled.punct.rulemerged.adjfix"
    rows_all = []
    for split in splits:
        p = ROOT / "assets_lzh/SUD_Classical_Chinese-Kyoto" / f"lzh_kyoto-sud-{split}.{suffix}.conllu"
        rows_all.extend(read_conllu_analects(p))

    candidates = []
    for sid, rows in rows_all:
        candidates.extend(find_candidates(sid, rows))

    print(f"candidates: {len(candidates)}")
    print("deprel distribution:", Counter(c["deprel"] for c in candidates))

    out_path = ROOT / "gold" / "lzh_analects_clause_features.json"
    out_path.write_text(json.dumps(candidates, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out_path}")

    # ---- Random forest under stratified k-fold CV ----
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.metrics import confusion_matrix
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline

    y = np.array([1 if c["deprel"] == "parataxis" else 0 for c in candidates])

    # collapse rare first_form values (n<5) to OTHER to avoid one-hot noise
    form_counts = Counter(c["dep_first_form"] for c in candidates)
    def form_bucket(f):
        return f if form_counts[f] >= 5 else "OTHER"

    import pandas as pd
    df = pd.DataFrame([{
        "dep_first_upos": c["dep_first_upos"],
        "dep_first_form": form_bucket(c["dep_first_form"]),
        "dep_len": c["dep_len"],
        "dep_has_subj": c["dep_has_subj"],
        "dep_has_neg": c["dep_has_neg"],
        "dep_has_coverb": c["dep_has_coverb"],
        "head_len": c["head_len"],
        "head_has_subj": c["head_has_subj"],
        "head_ends_final_particle": c["head_ends_final_particle"],
        "head_dep_token_distance": c["head_dep_token_distance"],
    } for c in candidates])

    cat_cols = ["dep_first_upos", "dep_first_form"]
    bool_cols = ["dep_has_subj", "dep_has_neg", "dep_has_coverb", "head_has_subj", "head_ends_final_particle"]
    num_cols = ["dep_len", "head_len", "head_dep_token_distance"]

    for c in bool_cols:
        df[c] = df[c].astype(int)

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ], remainder="passthrough")

    clf = Pipeline([
        ("pre", pre),
        ("rf", RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=5,
                                       random_state=0, class_weight="balanced")),
    ])

    X = df[cat_cols + bool_cols + num_cols]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_score(clf, X, y, cv=skf, scoring="accuracy")
    print(f"\n5-fold CV accuracy: {scores.mean()*100:.1f}% +/- {scores.std()*100:.1f}  (per-fold: {[f'{s*100:.1f}' for s in scores]})")
    print(f"majority-class baseline: {100*max(y.mean(), 1-y.mean()):.1f}%")
    print(f"strict-rule baseline (first_upos==VERB -> parataxis else mod): "
          f"{100*np.mean((df['dep_first_upos']=='VERB').astype(int)==y):.1f}%")

    # fit on all data once for feature importances + confusion matrix via CV predictions
    from sklearn.model_selection import cross_val_predict
    y_pred = cross_val_predict(clf, X, y, cv=skf)
    cm = confusion_matrix(y, y_pred)
    print(f"\nconfusion matrix (rows=true, cols=pred; 0=mod, 1=parataxis):\n{cm}")

    clf.fit(X, y)
    ohe = clf.named_steps["pre"].named_transformers_["cat"]
    feat_names = list(ohe.get_feature_names_out(cat_cols)) + bool_cols + num_cols
    importances = clf.named_steps["rf"].feature_importances_
    order = np.argsort(importances)[::-1]
    print("\nfeature importances (top 15):")
    for i in order[:15]:
        print(f"  {feat_names[i]:30s} {importances[i]:.4f}")


if __name__ == "__main__":
    main()
