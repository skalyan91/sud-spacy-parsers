#!/usr/bin/env python3
"""Resolve cross_unit_rules.py's RESIDUE boundaries (label=None, currently defaulting to
`parataxis` and left as separate sentence roots when --rules-only is used) for lzh, using the
v4-symbolic + SikuBERT-contextual classifier validated this session on Analects (KR1h0004) and
Zhanguo Ce (KR2e0003) in-unit clause pairs.

Scope: this pass covers those two texts only (both explicitly approved), and only IN-DOMAIN
residue boundaries -- both units' roots are VERB or ADJ, matching the classifier's training
domain (a NOUN-rooted unit is a different kind of link this classifier was never trained on).

Does NOT retrain the parser, touch package_sud.sh, or write a merged .conllu. Produces:
  gold/lzh_cross_unit_residue_resolved.json   -- every in-domain residue boundary + prediction
  gold/lzh_cross_unit_residue_review.csv      -- reviewable sample, blank judgement column
"""
import csv
import json
import pathlib
import re
import sys
from collections import Counter, defaultdict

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

sys.path.insert(0, "scripts")
import cross_unit_rules as cur

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKS = {"Analects": re.compile(r"^KR1h0004"), "ZhanguoCe": re.compile(r"^KR2e0003")}
FINAL_PART = {"也", "矣", "焉", "乎", "哉", "與", "邪"}
NEG = {"不", "弗", "未", "毋", "勿", "非", "無", "莫"}
CONF_HI, CONF_LO = 0.90, 0.10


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


def unit_features(rows, first_form, first_upos, followed_form, last_form, has_subj, has_neg,
                   has_coverb, has_yi):
    pass  # inline below; kept as a note that this mirrors v4's clause_info exactly


def build_unit_side_features(rows):
    """v1-style features for one 句讀 UNIT treated as a whole clause (its own root is the head)."""
    root = next((t for t in rows if t[6] == "0"), rows[0])
    real = [t for t in rows if t[3] != "PUNCT"]
    first = real[0] if real else rows[0]
    direct_subj = any(t[6] == root[0] and t[7] in ("subj", "subj@pass") for t in rows)
    has_neg = any(t[1] in NEG for t in rows)
    has_yi = "以" in "".join(t[1] for t in rows) and first[1] != "以"
    ends_final = rows[-1][1] in FINAL_PART if rows else False
    return {
        "first_upos": first[3], "first_form": first[1], "len": len(rows),
        "has_subj": direct_subj, "has_neg": has_neg, "has_yi": has_yi,
        "ends_final_particle": ends_final, "ends_close_quote": rows[-1][1] == "」" if rows else False,
    }


def load_clean_training():
    """Pooled, contamination-free (CrossUnit=rule excluded) in-unit training examples, both texts."""
    all_rows = []
    for path in ("gold/lzh_analects_clean_with_vecs.json", "gold/lzh_zhanguoce_clean_with_vecs.json"):
        d = json.load(open(ROOT / path))
        d = [c for c in d if not c["is_crossunit_rule"] and c["dep_first_form"] != "曰"]
        all_rows.extend(d)
    return all_rows


def make_pipeline(cat_cols, sk_cols):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("pca", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=20, random_state=0))]), sk_cols),
    ], remainder="passthrough")
    return Pipeline([("pre", pre), ("rf", RandomForestClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=5, random_state=0, class_weight="balanced"))])


CAT_COLS = ["dep_first_upos", "dep_first_form"]
BOOL_COLS = ["dep_has_subj", "dep_has_neg", "dep_has_coverb", "head_has_subj", "head_ends_final_particle",
             "dep_followed_by_ze", "dep_ends_close_quote", "dep_has_yi"]
NUM_COLS = ["dep_len", "head_len", "head_dep_token_distance"]
SK_COLS = [f"sk{i}" for i in range(768)]


def featurize(rows, form_counts):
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
            "dep_followed_by_ze": int(c["dep_followed_by_ze"]),
            "dep_ends_close_quote": int(c["dep_ends_close_quote"]),
            "dep_has_yi": int(c["dep_has_yi"]),
        }
        diff = np.array(c["dep_vec_768"]) - np.array(c["head_vec_768"])
        for i, v in enumerate(diff):
            row[f"sk{i}"] = v
        out.append(row)
    return pd.DataFrame(out)


def main():
    print("=== 1. sanity CV: pooled vs per-text (clean data) ===")
    pooled = load_clean_training()
    print(f"pooled clean training n={len(pooled)}")
    form_counts = Counter(c["dep_first_form"] for c in pooled)
    y = np.array([1 if c["deprel"] == "parataxis" else 0 for c in pooled])
    X = featurize(pooled, form_counts)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    clf = make_pipeline(CAT_COLS, SK_COLS)
    s = cross_val_score(clf, X[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS], y, cv=skf, scoring="accuracy")
    print(f"pooled CV accuracy: {s.mean()*100:.1f}% +/- {s.std()*100:.1f}")
    print("(per-text CLEAN numbers from the earlier verification pass: Analects 91.7%+/-2.8, "
          "ZhanguoCe 93.8%+/-1.3 -- compare against those)")

    print("\n=== 2. harvest cross_unit_rules on train, find in-domain residue on train+dev+test ===")
    train = cur.read(str(ROOT / "assets_lzh/SUD_Classical_Chinese-Kyoto/lzh_kyoto-sud-train.relabeled_ext.udep_ruled.punct.conllu"))
    rules, ev = cur.harvest(train, 0.90, 20)
    back, bev = cur.harvest_backward(train, 0.90, 20)

    residue = []
    for split in ("train", "dev", "test"):
        sents = cur.read(str(ROOT / f"assets_lzh/SUD_Classical_Chinese-Kyoto/lzh_kyoto-sud-{split}.relabeled_ext.udep_ruled.punct.conllu"))
        groups, cur_, curmeta, gid = [], [], None, None
        for meta, toks in sents:
            g = meta.get("sent_group")
            if g != gid and cur_:
                groups.append((curmeta, cur_))
                cur_ = []
            if not cur_:
                curmeta = meta
            gid = g
            cur_.append(toks)
        if cur_:
            groups.append((curmeta, cur_))
        for meta, units in groups:
            sid0 = meta.get("sent_id", "")
            work = next((w for w, rx in WORKS.items() if rx.match(sid0)), None)
            if work is None:
                continue
            for a, b in zip(units, units[1:]):
                direction, rel, label = cur.decide(a, b, rules, back)
                if label is not None:
                    continue
                a_root = next((t for t in a if t[6] == "0"), None)
                b_root = next((t for t in b if t[6] == "0"), None)
                if a_root is None or b_root is None or a_root[3] not in ("VERB", "ADJ") or b_root[3] not in ("VERB", "ADJ"):
                    continue
                residue.append({"work": work, "split": split, "a": a, "b": b,
                                 "a_root_tid": a_root[0], "b_root_tid": b_root[0]})

    print(f"in-domain residue boundaries: {Counter(r['work'] for r in residue)}")

    print("\n=== 3. build v4-style cross-unit features ===")
    for r in residue:
        af = build_unit_side_features(r["a"])
        bf = build_unit_side_features(r["b"])
        r["dep_first_upos"] = bf["first_upos"]; r["dep_first_form"] = bf["first_form"]
        r["dep_len"] = bf["len"]; r["dep_has_subj"] = bf["has_subj"]; r["dep_has_neg"] = bf["has_neg"]
        r["dep_has_coverb"] = any(t[3] == "ADP" for t in r["b"])
        r["dep_has_yi"] = bf["has_yi"]
        r["dep_ends_close_quote"] = bf["ends_close_quote"]
        r["dep_followed_by_ze"] = False  # cross-unit: nothing reliably "follows" the unit at this stage; conservative
        r["head_len"] = af["len"]; r["head_has_subj"] = af["has_subj"]
        r["head_ends_final_particle"] = af["ends_final_particle"]
        # NOTE: at a cross-unit boundary the two roots sit in DIFFERENT units entirely (never nested,
        # unlike the in-unit case where head's subtree CONTAINS dep's) -- token-id gap across the
        # whole document is not meaningful the same way, so use gap WITHIN the two-unit span instead.
        r["head_dep_token_distance"] = abs(int(r["b_root_tid"]) - int(r["a_root_tid"]))
        r["a_text"] = "".join(t[1] for t in r["a"])
        r["b_text"] = "".join(t[1] for t in r["b"])

    print("\n=== 4. live SikuBERT contextual embeddings (pair-local context: unit A + unit B concatenated) ===")
    tk = AutoTokenizer.from_pretrained("SIKU-BERT/sikubert")
    model = AutoModel.from_pretrained("SIKU-BERT/sikubert")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()

    BATCH = 32
    for i in range(0, len(residue), BATCH):
        chunk = residue[i:i + BATCH]
        char_lists = [[t[1] for t in r["a"]] + [t[1] for t in r["b"]] for r in chunk]
        enc = tk(char_lists, is_split_into_words=True, return_tensors="pt", padding=True,
                  truncation=True, max_length=256)
        wids = [enc.word_ids(j) for j in range(len(chunk))]
        enc_d = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            h = model(**enc_d).last_hidden_state.float().cpu().numpy()
        for j, r in enumerate(chunk):
            a_len = len(r["a"])
            a_root_wordidx = next(k for k, t in enumerate(r["a"]) if t[0] == r["a_root_tid"])
            b_root_wordidx = a_len + next(k for k, t in enumerate(r["b"]) if t[0] == r["b_root_tid"])
            word_to_subpos = {}
            for pos, w in enumerate(wids[j]):
                if w is not None and w not in word_to_subpos:
                    word_to_subpos[w] = pos
            ap = word_to_subpos.get(a_root_wordidx)
            bp = word_to_subpos.get(b_root_wordidx)
            if ap is None or bp is None:
                r["_novec"] = True
                continue
            r["head_vec_768"] = h[j, ap].tolist()
            r["dep_vec_768"] = h[j, bp].tolist()
        if i % (BATCH * 20) == 0:
            print(f"  {i}/{len(residue)}", flush=True)

    residue = [r for r in residue if "head_vec_768" in r]
    print(f"residue with vectors: {len(residue)}")

    print("\n=== 5. train FINAL classifier on ALL clean pooled in-unit data, apply to residue ===")
    clf = make_pipeline(CAT_COLS, SK_COLS)
    clf.fit(X[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS], y)

    Xr = featurize(residue, form_counts)
    proba = clf.predict_proba(Xr[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS])[:, 1]  # P(parataxis)
    proba = np.asarray(proba, dtype=float)
    print(f"proba distribution: min={proba.min():.3f} max={proba.max():.3f} mean={proba.mean():.3f} "
          f"median={np.median(proba):.3f}")
    hist, edges = np.histogram(proba, bins=10, range=(0, 1))
    for cnt, lo, hi in zip(hist, edges[:-1], edges[1:]):
        print(f"  [{lo:.1f}-{hi:.1f}): {cnt}")
    for r, p in zip(residue, proba):
        r["p_parataxis"] = float(p)
        r["predicted"] = "parataxis" if p >= 0.5 else "mod"
        r["resolved"] = bool(p >= CONF_HI or p <= CONF_LO)

    resolved = [r for r in residue if r["resolved"]]
    print(f"resolved at >={CONF_HI:.0%}/<={CONF_LO:.0%} confidence: {len(resolved)} / {len(residue)}")
    for work in WORKS:
        wr = [r for r in resolved if r["work"] == work]
        print(f"  {work}: {len(wr)} resolved, deprel split {dict(Counter(r['predicted'] for r in wr))}")

    print("\n=== 6. write outputs ===")
    def jsafe(v):
        if isinstance(v, (np.bool_, bool)):
            return bool(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        return v
    out_json = [{k: jsafe(v) for k, v in r.items() if k not in ("a", "b")} for r in residue]
    (ROOT / "gold/lzh_cross_unit_residue_resolved.json").write_text(
        json.dumps(out_json, ensure_ascii=False), encoding="utf-8")

    resolved_sorted = sorted(resolved, key=lambda r: abs(r["p_parataxis"] - 0.5))  # near-threshold first
    hi_conf = sorted(resolved, key=lambda r: -abs(r["p_parataxis"] - 0.5))[:25]
    sample = resolved_sorted[:25] + hi_conf
    seen = set()
    rows_csv = []
    for r in sample:
        key = (r["work"], r["a_root_tid"], r["b_root_tid"])
        if key in seen:
            continue
        seen.add(key)
        rows_csv.append(r)
    with open(ROOT / "gold/lzh_cross_unit_residue_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["work", "split", "a_text", "b_text", "predicted",
                                          "p_parataxis", "human_judgement"])
        w.writeheader()
        for r in rows_csv:
            w.writerow({"work": r["work"], "split": r["split"], "a_text": r["a_text"],
                        "b_text": r["b_text"], "predicted": r["predicted"],
                        "p_parataxis": round(r["p_parataxis"], 3), "human_judgement": ""})
    print(f"wrote gold/lzh_cross_unit_residue_resolved.json ({len(out_json)} rows) and "
          f"gold/lzh_cross_unit_residue_review.csv ({len(rows_csv)} rows)")


if __name__ == "__main__":
    main()
