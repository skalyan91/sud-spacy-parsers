#!/usr/bin/env python3
"""Extended within-language feature check for the parataxis-vs-mod distinction, adding features
motivated by the v1 random forest's actual errors (gold/lzh_analects_clause_triage.csv):
  - short ADV-initial (manner/circumstance) clauses gold `mod` but predicted `parataxis`
  - clauses inside quoted speech, or in a parallel-list construction, gold `parataxis` but
    predicted `mod`
New features: head_has_list_comma (、 anywhere in the head clause -- a list context), in_quote
(this pair sits inside an unclosed 「, counted from the sentence start), dep_second_upos (the
second non-punct token's UPOS, distinguishing ADV+VERB from bare VERB), head_is_speech_verb (head
form is in the same 伝達 speech-verb class sent_join.py's SPEECH_XPOS reads off the tagset --
generalises the 曰-quotative finding to the whole class), same_len (head_len == dep_len, a cheap
proxy for the parallel/list construction), dep_ends_final_particle (mirrors the existing
head_ends_final_particle). Companion to analyze_lzh_analects_clause_features.py; same exclusion of
the deterministic 曰-initial subtype.
"""
import re, json, pathlib
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
SENT_ID_RE = re.compile(r"^KR1h0004_(\d+)_par(\d+)_(\d+)-(\d+)(?:#(\d+))?$")

NEG_FORMS = {"不", "弗", "未", "毋", "勿", "非", "無", "莫"}
FINAL_PARTICLES = {"也", "矣", "焉", "乎", "哉", "與", "邪"}
LIST_COMMA = "、"
# The 伝達 ("transmission") XPOS field-4 class sent_join.py derives from the treebank's own tagset:
# 曰 謂 言 聞 問 命 聽 說 對 告 教 云 -- see scripts/sent_join.py SPEECH_XPOS.
SPEECH_FORMS = {"曰", "謂", "言", "聞", "問", "命", "聽", "說", "對", "告", "教", "云"}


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
    span, stack = set(), [root_id]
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
    second = real[1] if len(real) > 1 else None
    direct_subj = any(t[6] == root_id and t[7] in ("subj", "subj@pass") for t in toks)
    has_neg = any(t[1] in NEG_FORMS for t in toks)
    has_coverb = any(t[3] == "ADP" for t in toks)
    has_list_comma = any(t[1] == LIST_COMMA for t in toks)
    ends_final_particle = toks[-1][1] in FINAL_PARTICLES if toks else False
    return {
        "first_upos": first[3], "first_form": first[1], "second_upos": second[3] if second else "NONE",
        "len": len(toks), "direct_subj": direct_subj, "has_neg": has_neg, "has_coverb": has_coverb,
        "has_list_comma": has_list_comma, "ends_final_particle": ends_final_particle,
    }


def find_candidates(sent_id, rows):
    by_id = {r[0]: r for r in rows}
    ids_sorted = sorted(by_id, key=lambda x: int(x))
    # running quote-parity up to (not including) each token position, for `in_quote`
    quote_open_before = {}
    depth = 0
    for i in ids_sorted:
        quote_open_before[i] = depth
        f = by_id[i][1]
        if f == "「":
            depth += 1
        elif f == "」" and depth > 0:
            depth -= 1

    out = []
    for r in rows:
        tid, up, head, deprel = r[0], r[3], r[6], r[7]
        if head == "0" or head not in by_id:
            continue
        head_up = by_id[head][3]
        if up in ("VERB", "ADJ") and head_up in ("VERB", "ADJ") and deprel in ("parataxis", "mod"):
            dep_f = clause_features(rows, tid, by_id)
            head_f = clause_features(rows, head, by_id)
            out.append({
                "sent_id": sent_id, "deprel": deprel,
                "dep_first_upos": dep_f["first_upos"], "dep_first_form": dep_f["first_form"],
                "dep_second_upos": dep_f["second_upos"], "dep_len": dep_f["len"],
                "dep_has_subj": dep_f["direct_subj"], "dep_has_neg": dep_f["has_neg"],
                "dep_has_coverb": dep_f["has_coverb"], "dep_ends_final_particle": dep_f["ends_final_particle"],
                "head_len": head_f["len"], "head_has_subj": head_f["direct_subj"],
                "head_ends_final_particle": head_f["ends_final_particle"],
                "head_has_list_comma": head_f["has_list_comma"] or dep_f["has_list_comma"],
                "head_dep_token_distance": abs(int(tid) - int(head)),
                "same_len": dep_f["len"] == head_f["len"],
                "head_is_speech_verb": by_id[head][1] in SPEECH_FORMS,
                "in_quote": quote_open_before.get(head, 0) > 0,
            })
    return out


def main():
    splits = ["train", "dev", "test"]
    suffix = "relabeled_ext.udep_ruled.punct.rulemerged.adjfix"
    candidates = []
    for split in splits:
        p = ROOT / "assets_lzh/SUD_Classical_Chinese-Kyoto" / f"lzh_kyoto-sud-{split}.{suffix}.conllu"
        for sid, rows in read_conllu_analects(p):
            candidates.extend(find_candidates(sid, rows))

    print(f"candidates: {len(candidates)}")
    print("deprel distribution:", Counter(c["deprel"] for c in candidates))
    d = [c for c in candidates if c["dep_first_form"] != "曰"]
    print(f"after excluding 曰-initial (deterministic parataxis): {len(d)}")

    out_path = ROOT / "gold" / "lzh_analects_clause_features_v2.json"
    out_path.write_text(json.dumps(candidates, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out_path}")

    import numpy as np, pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
    from sklearn.metrics import confusion_matrix
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline

    y = np.array([1 if c["deprel"] == "parataxis" else 0 for c in d])
    form_counts = Counter(c["dep_first_form"] for c in d)
    def bucket(f): return f if form_counts[f] >= 5 else "OTHER"

    df = pd.DataFrame([{
        "dep_first_upos": c["dep_first_upos"], "dep_first_form": bucket(c["dep_first_form"]),
        "dep_second_upos": c["dep_second_upos"],
        "dep_len": c["dep_len"], "dep_has_subj": int(c["dep_has_subj"]),
        "dep_has_neg": int(c["dep_has_neg"]), "dep_has_coverb": int(c["dep_has_coverb"]),
        "dep_ends_final_particle": int(c["dep_ends_final_particle"]),
        "head_len": c["head_len"], "head_has_subj": int(c["head_has_subj"]),
        "head_ends_final_particle": int(c["head_ends_final_particle"]),
        "head_has_list_comma": int(c["head_has_list_comma"]),
        "head_dep_token_distance": c["head_dep_token_distance"],
        "same_len": int(c["same_len"]), "head_is_speech_verb": int(c["head_is_speech_verb"]),
        "in_quote": int(c["in_quote"]),
    } for c in d])

    cat_cols = ["dep_first_upos", "dep_first_form", "dep_second_upos"]
    bool_cols = ["dep_has_subj", "dep_has_neg", "dep_has_coverb", "dep_ends_final_particle",
                 "head_has_subj", "head_ends_final_particle", "head_has_list_comma", "same_len",
                 "head_is_speech_verb", "in_quote"]
    num_cols = ["dep_len", "head_len", "head_dep_token_distance"]
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)], remainder="passthrough")
    clf = Pipeline([
        ("pre", pre),
        ("rf", RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=5,
                                       random_state=0, class_weight="balanced")),
    ])
    X = df[cat_cols + bool_cols + num_cols]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_score(clf, X, y, cv=skf, scoring="accuracy")
    print(f"\nv2 5-fold CV accuracy (曰 excluded): {scores.mean()*100:.1f}% +/- {scores.std()*100:.1f} "
          f"(per-fold: {[f'{s*100:.1f}' for s in scores]})")
    print(f"majority baseline: {100*max(y.mean(), 1-y.mean()):.1f}%")

    y_pred = cross_val_predict(clf, X, y, cv=skf)
    cm = confusion_matrix(y, y_pred)
    print(f"confusion matrix (0=mod,1=parataxis):\n{cm}")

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
