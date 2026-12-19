#!/usr/bin/env python3
"""Triage list for the Analects parataxis-vs-mod pilot: fit the within-language
random-forest classifier (see analyze_lzh_analects_clause_features.py) with
out-of-fold probabilities, exclude the near-deterministic 曰-quotative subtype,
and rank the rest by how UNCONFIDENT/WRONG the classifier is -- those are the
cases most worth spending hand-review or translation-alignment effort on, rather
than reviewing all 422 candidates uniformly."""
import re, json, csv, pathlib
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
                    m = SENT_ID_RE.match(cur_id)
                    if m:
                        yield (cur_id, int(m.group(1)), int(m.group(2)), cur_rows)
                cur_id, cur_rows = None, []
            elif not line.startswith("#"):
                f_ = line.split("\t")
                if "-" in f_[0] or "." in f_[0]:
                    continue
                cur_rows.append(f_)
    if cur_id and cur_id.startswith("KR1h0004") and "_title" not in cur_id:
        m = SENT_ID_RE.match(cur_id)
        if m:
            yield (cur_id, int(m.group(1)), int(m.group(2)), cur_rows)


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


def clause_info(rows, root_id, by_id):
    ids = subtree_ids(rows, root_id)
    toks = [by_id[i] for i in ids]
    real = [t for t in toks if t[3] != "PUNCT"]
    first = real[0] if real else toks[0]
    direct_subj = any(t[6] == root_id and t[7] in ("subj", "subj@pass") for t in toks)
    has_neg = any(t[1] in NEG_FORMS for t in toks)
    has_coverb = any(t[3] == "ADP" for t in toks)
    ends_final_particle = toks[-1][1] in FINAL_PARTICLES if toks else False
    text = "".join(t[1] for t in toks)
    return {
        "text": text, "first_upos": first[3], "first_form": first[1], "len": len(toks),
        "direct_subj": direct_subj, "has_neg": has_neg, "has_coverb": has_coverb,
        "ends_final_particle": ends_final_particle,
    }


def find_candidates(sent_id, book, chap, rows):
    by_id = {r[0]: r for r in rows}
    out = []
    for r in rows:
        tid, up, head, deprel = r[0], r[3], r[6], r[7]
        if head == "0" or head not in by_id:
            continue
        head_up = by_id[head][3]
        if up in ("VERB", "ADJ") and head_up in ("VERB", "ADJ") and deprel in ("parataxis", "mod"):
            dep_f = clause_info(rows, tid, by_id)
            head_f = clause_info(rows, head, by_id)
            out.append({
                "sent_id": sent_id, "book": book, "chapter": chap,
                "dep_tid": tid, "head_tid": head, "deprel": deprel,
                "head_clause": head_f["text"], "dep_clause": dep_f["text"],
                "dep_first_upos": dep_f["first_upos"], "dep_first_form": dep_f["first_form"],
                "dep_len": dep_f["len"], "dep_has_subj": dep_f["direct_subj"],
                "dep_has_neg": dep_f["has_neg"], "dep_has_coverb": dep_f["has_coverb"],
                "head_len": head_f["len"], "head_has_subj": head_f["direct_subj"],
                "head_ends_final_particle": head_f["ends_final_particle"],
                "head_dep_token_distance": abs(int(tid) - int(head)),
            })
    return out


def main():
    splits = ["train", "dev", "test"]
    suffix = "relabeled_ext.udep_ruled.punct.rulemerged.adjfix"
    candidates = []
    for split in splits:
        p = ROOT / "assets_lzh/SUD_Classical_Chinese-Kyoto" / f"lzh_kyoto-sud-{split}.{suffix}.conllu"
        for sid, book, chap, rows in read_conllu_analects(p):
            candidates.extend(find_candidates(sid, book, chap, rows))
    print(f"total candidates: {len(candidates)}")

    quotative = [c for c in candidates if c["dep_first_form"] == "曰"]
    rest = [c for c in candidates if c["dep_first_form"] != "曰"]
    assert all(c["deprel"] == "parataxis" for c in quotative), "曰-initial exception found -- re-check before excluding"
    print(f"excluded as near-deterministic quotative (曰-initial, {len(quotative)} cases, all parataxis): not triaged")
    print(f"remaining for triage: {len(rest)}")

    import numpy as np, pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline

    y = np.array([1 if c["deprel"] == "parataxis" else 0 for c in rest])
    form_counts = Counter(c["dep_first_form"] for c in rest)
    def bucket(f):
        return f if form_counts[f] >= 5 else "OTHER"

    df = pd.DataFrame([{
        "dep_first_upos": c["dep_first_upos"], "dep_first_form": bucket(c["dep_first_form"]),
        "dep_len": c["dep_len"], "dep_has_subj": int(c["dep_has_subj"]),
        "dep_has_neg": int(c["dep_has_neg"]), "dep_has_coverb": int(c["dep_has_coverb"]),
        "head_len": c["head_len"], "head_has_subj": int(c["head_has_subj"]),
        "head_ends_final_particle": int(c["head_ends_final_particle"]),
        "head_dep_token_distance": c["head_dep_token_distance"],
    } for c in rest])

    cat_cols = ["dep_first_upos", "dep_first_form"]
    bool_cols = ["dep_has_subj", "dep_has_neg", "dep_has_coverb", "head_has_subj", "head_ends_final_particle"]
    num_cols = ["dep_len", "head_len", "head_dep_token_distance"]
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)], remainder="passthrough")
    clf = Pipeline([
        ("pre", pre),
        ("rf", RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=5,
                                       random_state=0, class_weight="balanced")),
    ])
    X = df[cat_cols + bool_cols + num_cols]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    proba = cross_val_predict(clf, X, y, cv=skf, method="predict_proba")[:, 1]  # P(parataxis), out-of-fold

    for c, p in zip(rest, proba):
        c["p_parataxis"] = round(float(p), 3)
        c["predicted"] = "parataxis" if p >= 0.5 else "mod"
        c["correct"] = c["predicted"] == c["deprel"]
        c["confidence"] = round(abs(p - 0.5) * 2, 3)  # 0 = coin flip, 1 = certain

    # triage rank: wrong predictions first (by confidence desc = "confidently wrong" worst),
    # then correct-but-low-confidence predictions
    wrong = sorted([c for c in rest if not c["correct"]], key=lambda c: -c["confidence"])
    unsure_correct = sorted([c for c in rest if c["correct"]], key=lambda c: c["confidence"])
    ranked = wrong + unsure_correct

    out_csv = ROOT / "gold" / "lzh_analects_clause_triage.csv"
    cols = ["rank", "sent_id", "book", "chapter", "deprel", "predicted", "p_parataxis",
            "confidence", "correct", "head_clause", "dep_clause", "user_judgement"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, c in enumerate(ranked, 1):
            w.writerow({
                "rank": i, "sent_id": c["sent_id"], "book": c["book"], "chapter": c["chapter"],
                "deprel": c["deprel"], "predicted": c["predicted"], "p_parataxis": c["p_parataxis"],
                "confidence": c["confidence"], "correct": c["correct"],
                "head_clause": c["head_clause"], "dep_clause": c["dep_clause"], "user_judgement": "",
            })
    print(f"wrote {out_csv} ({len(ranked)} rows, ranked hardest-first: "
          f"{len(wrong)} model-vs-gold disagreements, then {len(unsure_correct)} low-confidence-but-correct)")
    print(f"top of the list = highest triage priority (confidently wrong first, then near-coin-flip)")

    (ROOT / "gold" / "lzh_analects_clause_triage_raw.json").write_text(
        json.dumps(ranked, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
