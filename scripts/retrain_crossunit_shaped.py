#!/usr/bin/env python3
"""Retrain the lzh parataxis/mod classifier on CROSS-UNIT-SHAPED features/context, built from
genuine in-unit gold pairs, to close the train/apply domain gap that made
resolve_lzh_cross_unit_residue.py's first pass fail (0/6550 residue boundaries crossed the
90%/10% confidence gate).

Two degradations applied to TRAINING data, matching exactly what residue boundaries look like:
  1. `dep_followed_by_ze` forced False (residue has no reliable "next token after this unit").
  2. SikuBERT context re-encoded PAIR-LOCAL: head-side span (head's own clause, dep's embedded
     subtree EXCLUDED -- so it doesn't overlap dep's span, exactly as two disjoint 句讀 units
     never overlap) concatenated with dep-side span, encoded alone with no surrounding sentence.
     (The residue script's "unit A"/"unit B" are naturally disjoint; in-unit head/dep are NOT --
     dep's subtree sits INSIDE head's full subtree -- so head-side span here is
     head_full_span MINUS dep_span, not head_full_span verbatim. This is a design choice beyond
     what the directive specified verbatim, needed to genuinely match cross-unit shape.)

head_dep_token_distance is NOT changed: both the existing in-unit script and the residue script
already compute it identically (abs(dep_root_tid - head_root_tid), root-to-root) -- confirmed by
reading both sources; no fix needed there.

Ablates the two degradations independently, then applies the fully cross-unit-shaped classifier to
the existing 6550-boundary residue file (already pair-local + dep_followed_by_ze=False, so no new
residue-side encoding needed)."""
import json
import pathlib
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from transformers import AutoModel, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKS = {"Analects": ("KR1h0004", "gold/lzh_analects_clean_with_vecs.json"),
         "ZhanguoCe": ("KR2e0003", "gold/lzh_zhanguoce_clean_with_vecs.json")}
FINAL_PART = {"也", "矣", "焉", "乎", "哉", "與", "邪"}
NEG = {"不", "弗", "未", "毋", "勿", "非", "無", "莫"}
CONF_HI, CONF_LO = 0.90, 0.10

CAT_COLS = ["dep_first_upos", "dep_first_form"]
BOOL_COLS = ["dep_has_subj", "dep_has_neg", "dep_has_coverb", "head_has_subj", "head_ends_final_particle",
             "dep_followed_by_ze", "dep_ends_close_quote", "dep_has_yi"]
NUM_COLS = ["dep_len", "head_len", "head_dep_token_distance"]
SK_COLS = [f"sk{i}" for i in range(768)]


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


def span_features(rows, span, root_id, exclude_before_first_check=True):
    span_set = set(span)
    toks = [next(r for r in rows if r[0] == i) for i in span]
    real = [t for t in toks if t[3] != "PUNCT"]
    first = real[0] if real else toks[0]
    direct_subj = any(t[6] == root_id and t[7] in ("subj", "subj@pass") for t in toks)
    has_neg = any(t[1] in NEG for t in toks)
    has_yi = "以" in "".join(t[1] for t in toks) and first[1] != "以"
    ends_final = toks[-1][1] in FINAL_PART if toks else False
    ends_close_quote = toks[-1][1] == "」" if toks else False
    has_coverb = any(t[3] == "ADP" for t in toks)
    return {
        "first_upos": first[3], "first_form": first[1], "len": len(toks),
        "has_subj": direct_subj, "has_neg": has_neg, "has_yi": has_yi,
        "ends_final_particle": ends_final, "ends_close_quote": ends_close_quote,
        "has_coverb": has_coverb, "toks": toks,
    }


def load_source_conllu():
    """sent_id -> rows, for the clean (pre-merge) source both texts were built from."""
    by_sent = {}
    for split in ("train", "dev", "test"):
        path = ROOT / "assets_lzh/SUD_Classical_Chinese-Kyoto" / f"lzh_kyoto-sud-{split}.relabeled_ext.udep_ruled.punct.rulemerged.adjfix.conllu"
        cur_id, rows = None, []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line.startswith("# sent_id"):
                    cur_id = line.split("=", 1)[1].strip()
                elif not line.strip():
                    if cur_id:
                        by_sent[cur_id] = rows
                    cur_id, rows = None, []
                elif not line.startswith("#"):
                    f_ = line.split("\t")
                    if "-" in f_[0] or "." in f_[0]:
                        continue
                    rows.append(f_)
        if cur_id:
            by_sent[cur_id] = rows
    return by_sent


def make_pipeline():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("pca", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=20, random_state=0))]), SK_COLS),
    ], remainder="passthrough")
    return Pipeline([("pre", pre), ("rf", RandomForestClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=5, random_state=0, class_weight="balanced"))])


def featurize(rows, form_counts, dep_vec_key, head_vec_key, force_no_ze):
    def bucket(f):
        return f if form_counts.get(f, 0) >= 5 else "OTHER"
    out = []
    for c in rows:
        row = {
            "dep_first_upos": c["dep_first_upos"], "dep_first_form": bucket(c["dep_first_form"]),
            "dep_len": c["dep_len"], "dep_has_subj": int(c["dep_has_subj"]),
            "dep_has_neg": int(c["dep_has_neg"]), "dep_has_coverb": int(c["dep_has_coverb"]),
            "head_len": c["head_len"], "head_has_subj": int(c["head_has_subj"]),
            "head_ends_final_particle": int(c["head_ends_final_particle"]),
            "head_dep_token_distance": c["head_dep_token_distance"],
            "dep_followed_by_ze": 0 if force_no_ze else int(c["dep_followed_by_ze"]),
            "dep_ends_close_quote": int(c["dep_ends_close_quote"]),
            "dep_has_yi": int(c["dep_has_yi"]),
        }
        diff = np.array(c[dep_vec_key]) - np.array(c[head_vec_key])
        for i, v in enumerate(diff):
            row[f"sk{i}"] = v
        out.append(row)
    return pd.DataFrame(out)


def main():
    print("=== load pooled clean training pairs ===")
    pooled = []
    for work, (prefix, path) in WORKS.items():
        d = json.load(open(ROOT / path))
        d = [c for c in d if not c["is_crossunit_rule"] and c["dep_first_form"] != "曰"]
        for c in d:
            c["work"] = work
        pooled.extend(d)
    print(f"pooled n={len(pooled)}")

    print("=== recompute head-side features EXCLUDING dep's own subtree (disjoint-span shape) ===")
    by_sent = load_source_conllu()
    skipped = 0
    for c in pooled:
        rows = by_sent.get(c["sent_id"])
        if rows is None:
            c["_bad"] = True
            skipped += 1
            continue
        dep_span = subtree_ids(rows, c["dep_tid"])
        head_full_span = subtree_ids(rows, c["head_tid"])
        head_only_span = sorted(set(head_full_span) - set(dep_span), key=lambda x: int(x))
        if not head_only_span:
            c["_bad"] = True
            skipped += 1
            continue
        hf = span_features(rows, head_only_span, c["head_tid"])
        df = span_features(rows, dep_span, c["dep_tid"])
        # dep-side features stay as computed fresh (should match the JSON's originals closely;
        # recomputed for self-consistency with the new head-only span construction)
        c["dep_first_upos"] = df["first_upos"]; c["dep_first_form"] = df["first_form"]
        c["dep_len"] = df["len"]; c["dep_has_subj"] = df["has_subj"]; c["dep_has_neg"] = df["has_neg"]
        c["dep_has_coverb"] = df["has_coverb"]; c["dep_has_yi"] = df["has_yi"]
        c["dep_ends_close_quote"] = df["ends_close_quote"]
        # head-side: now the SHRUNK span (dep excluded), matching a genuine disjoint "unit A"
        c["head_len"] = hf["len"]; c["head_has_subj"] = hf["has_subj"]
        c["head_ends_final_particle"] = hf["ends_final_particle"]
        c["head_dep_token_distance"] = abs(int(c["dep_tid"]) - int(c["head_tid"]))  # unchanged; already root-to-root in both scripts
        c["_head_only_span"] = head_only_span
        c["_dep_span"] = dep_span
        c["_rows"] = rows
    pooled = [c for c in pooled if not c.get("_bad")]
    print(f"usable after span recompute: {len(pooled)} ({skipped} skipped, missing sentence)")

    print("=== live SikuBERT, pair-local context (head_only_span + dep_span concatenated, no sentence) ===")
    tk = AutoTokenizer.from_pretrained("SIKU-BERT/sikubert")
    model = AutoModel.from_pretrained("SIKU-BERT/sikubert")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()

    BATCH = 32
    for i in range(0, len(pooled), BATCH):
        chunk = pooled[i:i + BATCH]
        char_lists = []
        for c in chunk:
            rows = c["_rows"]
            by_id = {r[0]: r for r in rows}
            a_toks = [by_id[t][1] for t in c["_head_only_span"]]
            b_toks = [by_id[t][1] for t in c["_dep_span"]]
            char_lists.append(a_toks + b_toks)
        enc = tk(char_lists, is_split_into_words=True, return_tensors="pt", padding=True,
                  truncation=True, max_length=256)
        wids = [enc.word_ids(j) for j in range(len(chunk))]
        enc_d = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            h = model(**enc_d).last_hidden_state.float().cpu().numpy()
        for j, c in enumerate(chunk):
            a_len = len(c["_head_only_span"])
            a_root_wordidx = c["_head_only_span"].index(c["head_tid"]) if c["head_tid"] in c["_head_only_span"] else None
            b_root_wordidx = (a_len + c["_dep_span"].index(c["dep_tid"])) if c["dep_tid"] in c["_dep_span"] else None
            word_to_subpos = {}
            for pos, w in enumerate(wids[j]):
                if w is not None and w not in word_to_subpos:
                    word_to_subpos[w] = pos
            ap = word_to_subpos.get(a_root_wordidx) if a_root_wordidx is not None else None
            bp = word_to_subpos.get(b_root_wordidx) if b_root_wordidx is not None else None
            if ap is None or bp is None:
                c["_novec"] = True
                continue
            c["head_vec_pairlocal"] = h[j, ap].tolist()
            c["dep_vec_pairlocal"] = h[j, bp].tolist()
        if i % (BATCH * 20) == 0:
            print(f"  {i}/{len(pooled)}", flush=True)

    before = len(pooled)
    pooled = [c for c in pooled if "head_vec_pairlocal" in c]
    print(f"with pair-local vectors: {len(pooled)} (dropped {before - len(pooled)})")

    form_counts = Counter(c["dep_first_form"] for c in pooled)
    y = np.array([1 if c["deprel"] == "parataxis" else 0 for c in pooled])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    print("\n=== CV: four variants ===")
    variants = {
        "A. baseline (full-context, real ze)":       ("dep_vec_768", "head_vec_768", False),
        "B. full-context + forced no-ze (ablation)":  ("dep_vec_768", "head_vec_768", True),
        "C. pair-local + real ze (ablation)":         ("dep_vec_pairlocal", "head_vec_pairlocal", False),
        "D. pair-local + forced no-ze (fully shaped)": ("dep_vec_pairlocal", "head_vec_pairlocal", True),
    }
    results = {}
    for name, (dk, hk, force_ze) in variants.items():
        X = featurize(pooled, form_counts, dk, hk, force_ze)
        clf = make_pipeline()
        s = cross_val_score(clf, X[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS], y, cv=skf, scoring="accuracy")
        results[name] = s
        print(f"{name}: {s.mean()*100:.1f}% +/- {s.std()*100:.1f}  (per-fold: {[f'{x*100:.1f}' for x in s]})")

    print("\n=== train FINAL classifier on variant D (fully cross-unit-shaped), apply to residue ===")
    Xd = featurize(pooled, form_counts, "dep_vec_pairlocal", "head_vec_pairlocal", True)
    clf = make_pipeline()
    clf.fit(Xd[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS], y)

    residue = json.load(open(ROOT / "gold/lzh_cross_unit_residue_resolved.json"))
    print(f"residue n={len(residue)}")
    # residue already has dep_vec_768/head_vec_768 = PAIR-LOCAL vectors (unit A + unit B concatenated,
    # per resolve_lzh_cross_unit_residue.py) and dep_followed_by_ze already False -- exactly variant D's shape.
    Xr = featurize(residue, form_counts, "dep_vec_768", "head_vec_768", False)  # already False in the data; don't force twice
    proba = clf.predict_proba(Xr[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS])[:, 1]
    proba = np.asarray(proba, dtype=float)
    print(f"NEW proba distribution: min={proba.min():.3f} max={proba.max():.3f} mean={proba.mean():.3f} median={np.median(proba):.3f}")
    hist, edges = np.histogram(proba, bins=10, range=(0, 1))
    for cnt, lo, hi in zip(hist, edges[:-1], edges[1:]):
        print(f"  [{lo:.1f}-{hi:.1f}): {cnt}")

    resolved = [(r, p) for r, p in zip(residue, proba) if p >= CONF_HI or p <= CONF_LO]
    print(f"NEW resolved at >={CONF_HI:.0%}/<={CONF_LO:.0%}: {len(resolved)} / {len(residue)}")
    by_work = Counter(r["work"] for r, p in resolved)
    print(f"  by work: {dict(by_work)}")
    split_lbl = Counter(("parataxis" if p >= 0.5 else "mod") for r, p in resolved)
    print(f"  deprel split: {dict(split_lbl)}")

    if resolved:
        import csv
        with open(ROOT / "gold/lzh_cross_unit_residue_review_v2.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["work", "split", "a_text", "b_text", "predicted", "p_parataxis", "human_judgement"])
            w.writeheader()
            for r, p in sorted(resolved, key=lambda rp: -abs(rp[1] - 0.5))[:40]:
                w.writerow({"work": r["work"], "split": r["split"], "a_text": r["a_text"], "b_text": r["b_text"],
                            "predicted": "parataxis" if p >= 0.5 else "mod", "p_parataxis": round(float(p), 3),
                            "human_judgement": ""})
        print("wrote gold/lzh_cross_unit_residue_review_v2.csv")
    else:
        print("nothing resolved -- no v2 review CSV written")


if __name__ == "__main__":
    main()
