#!/usr/bin/env python3
"""Retrain the direction classifier on DISJOINT-SPAN training pairs (the nesting-bug fix from
analyze_direction_classifier_errors.py) and re-score the same 6550 residue boundaries, to see how
much the fix changes the residue predictions. Residue pairs were ALREADY properly disjoint (two
separate 句讀 units, not subtree-derived) -- only the training side needed the fix."""
import json
import pathlib
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, "scripts")
import cross_unit_rules as cur
import analyze_direction_classifier_errors as fixed

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKS = {"Analects": re.compile(r"^KR1h0004"), "ZhanguoCe": re.compile(r"^KR2e0003")}
DECLARED_BACK = set(cur.DECLARED_ANTECEDENT) | set(cur.DECLARED_CONSEQUENT)

CAT_COLS = ["b_first_upos", "b_first_form"]
BOOL_COLS = ["a_has_subj", "a_has_neg", "a_has_yi", "a_ends_final_particle",
             "b_has_subj", "b_has_neg", "b_has_yi", "b_ends_close_quote",
             "a_has_internal_mod", "b_has_internal_mod", "deprel_set_match",
             "a_has_cond_marker", "b_has_cond_marker"]
NUM_COLS = ["a_len", "b_len", "token_distance"]
SK_COLS = [f"sk{i}" for i in range(768)]
BATCH = 32


def side_features(rows_span, by_id):
    return fixed.side_features(rows_span, by_id)


def main():
    print("=== 1. fixed (disjoint-span) training pairs ===")
    pairs = fixed.build_pairs()
    print(f"n = {len(pairs)}")

    tk = AutoTokenizer.from_pretrained("SIKU-BERT/sikubert")
    model = AutoModel.from_pretrained("SIKU-BERT/sikubert")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()

    print("=== 2. SikuBERT vectors, training pairs (exact root-token position, disjoint spans) ===")
    for i in range(0, len(pairs), BATCH):
        chunk = pairs[i:i + BATCH]
        char_lists = [c["_a_chars"] + c["_b_chars"] for c in chunk]
        enc = tk(char_lists, is_split_into_words=True, return_tensors="pt", padding=True,
                  truncation=True, max_length=256)
        wids = [enc.word_ids(j) for j in range(len(chunk))]
        enc_d = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            h = model(**enc_d).last_hidden_state.float().cpu().numpy()
        # exact root position within the (now disjoint) span, matching the validated
        # single-root-token methodology -- not mean-pooling, per the 2026-09-18 correction.
        for j, c in enumerate(chunk):
            a_len = len(c["_a_chars"])
            a_wi, b_wi = c["_a_root_idx"], a_len + c["_b_root_idx"]
            word_to_subpos = {}
            for pos, w in enumerate(wids[j]):
                if w is not None and w not in word_to_subpos:
                    word_to_subpos[w] = pos
            ap, bp = word_to_subpos.get(a_wi), word_to_subpos.get(b_wi)
            if ap is None or bp is None:
                continue
            c["a_vec"] = h[j, ap].tolist()
            c["b_vec"] = h[j, bp].tolist()
        if i % (BATCH * 20) == 0:
            print(f"    {i}/{len(pairs)}", flush=True)
    pairs = [c for c in pairs if "a_vec" in c]
    print(f"  with vectors: {len(pairs)}")

    print("=== 3. train final classifier ===")
    y = np.array([1 if c["backward"] else 0 for c in pairs])
    form_counts = Counter(c["b_first_form"] for c in pairs)
    def bucket(f):
        return f if form_counts.get(f, 0) >= 5 else "OTHER"
    def featurize(rows, fc):
        out = []
        for c in rows:
            row = {"b_first_upos": c["b_first_upos"], "b_first_form": (c["b_first_form"] if fc.get(c["b_first_form"], 0) >= 5 else "OTHER"),
                   "a_len": c["a_len"], "b_len": c["b_len"], "token_distance": c["token_distance"],
                   "a_has_subj": int(c["a_has_subj"]), "a_has_neg": int(c["a_has_neg"]),
                   "a_has_yi": int(c["a_has_yi"]), "a_ends_final_particle": int(c["a_ends_final_particle"]),
                   "b_has_subj": int(c["b_has_subj"]), "b_has_neg": int(c["b_has_neg"]),
                   "b_has_yi": int(c["b_has_yi"]), "b_ends_close_quote": int(c["b_ends_close_quote"]),
                   "a_has_internal_mod": int(c["a_has_internal_mod"]),
                   "b_has_internal_mod": int(c["b_has_internal_mod"]),
                   "deprel_set_match": int(c["deprel_set_match"]),
                   "a_has_cond_marker": int(c["a_has_cond_marker"]),
                   "b_has_cond_marker": int(c["b_has_cond_marker"])}
            diff = np.array(c["b_vec"]) - np.array(c["a_vec"])
            for i, v in enumerate(diff):
                row[f"sk{i}"] = v
            out.append(row)
        return pd.DataFrame(out)

    X = featurize(pairs, form_counts)
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("pca", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=20, random_state=0))]), SK_COLS),
    ], remainder="passthrough")
    clf = Pipeline([("pre", pre), ("rf", RandomForestClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=5, random_state=0, class_weight="balanced"))])
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    cv_scores = cross_val_score(clf, X[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS], y, cv=skf, scoring="accuracy")
    print(f"  CV accuracy WITH the 3 new deprel-structure features: {cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}"
          f"  (majority {100*max(y.mean(), 1-y.mean()):.2f}%)")
    clf.fit(X[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS], y)
    print("  fitted on all training data")

    print("=== 4. re-extract + re-score residue (residue itself is already disjoint, unchanged) ===")
    rules, ev = cur.harvest(cur.read(str(ROOT / "assets_lzh/SUD_Classical_Chinese-Kyoto/lzh_kyoto-sud-train.relabeled_ext.udep_ruled.punct.conllu")), 0.90, 20)
    back, bev = cur.harvest_backward(cur.read(str(ROOT / "assets_lzh/SUD_Classical_Chinese-Kyoto/lzh_kyoto-sud-train.relabeled_ext.udep_ruled.punct.conllu")), 0.90, 20)

    residue_by_key = {}
    for split in ("train", "dev", "test"):
        path = ROOT / f"assets_lzh/SUD_Classical_Chinese-Kyoto/lzh_kyoto-sud-{split}.relabeled_ext.udep_ruled.punct.conllu"
        sents = cur.read(str(path))
        groups, cur_units, cur_sids, gid = [], [], [], None
        for meta, toks in sents:
            g = meta.get("sent_group")
            if g != gid and cur_units:
                groups.append((cur_sids, cur_units))
                cur_units, cur_sids = [], []
            cur_units.append(toks)
            cur_sids.append(meta.get("sent_id", ""))
            gid = g
        if cur_units:
            groups.append((cur_sids, cur_units))
        for work, rx in WORKS.items():
            sel = [(sids, units) for sids, units in groups if sids and rx.match(sids[0])]
            for gi, (sids, units) in enumerate(sel):
                for bi, (a, b) in enumerate(zip(units, units[1:])):
                    direction, rel, label = cur.decide(a, b, rules, back)
                    if label is not None:
                        continue
                    a_root = next((t for t in a if t[6] == "0"), None)
                    b_root = next((t for t in b if t[6] == "0"), None)
                    if a_root is None or b_root is None or a_root[3] not in ("VERB", "ADJ") or b_root[3] not in ("VERB", "ADJ"):
                        continue
                    first = next((t for t in b if t[3] != "PUNCT"), b[0])
                    if first[1] == "曰":
                        continue
                    af = side_features([t[0] for t in a], {t[0]: t for t in a})
                    bf = side_features([t[0] for t in b], {t[0]: t for t in b})
                    a_has_subj = any(t[6] == a_root[0] and t[7] in ("subj", "subj@pass") for t in a)
                    b_has_subj = any(t[6] == b_root[0] and t[7] in ("subj", "subj@pass") for t in b)
                    residue_by_key[(work, split, gi, bi)] = {
                        "a_len": af["len"], "a_has_subj": a_has_subj, "a_has_neg": af["has_neg"],
                        "a_has_yi": af["has_yi"], "a_ends_final_particle": af["ends_final_particle"],
                        "b_first_upos": bf["first_upos"], "b_first_form": bf["first_form"],
                        "b_len": bf["len"], "b_has_subj": b_has_subj, "b_has_neg": bf["has_neg"],
                        "b_has_yi": bf["has_yi"], "b_ends_close_quote": bf["ends_close_quote"],
                        "token_distance": abs(int(b_root[0]) - int(a_root[0])),
                        "a_has_internal_mod": af["has_internal_mod"], "b_has_internal_mod": bf["has_internal_mod"],
                        "deprel_set_match": af["deprel_set"] == bf["deprel_set"] and bool(af["deprel_set"]),
                        "a_has_cond_marker": af["has_cond_marker"], "b_has_cond_marker": bf["has_cond_marker"],
                        "a_text": "".join(t[1] for t in a), "b_text": "".join(t[1] for t in b),
                        # exact root position (residue units are already whole, disjoint 句讀 units --
                        # no nesting issue here, but keep the SAME root-token encoding as training,
                        # not mean-pooling, so the comparison isolates the training-side fix only.
                        "_a_chars": [t[1] for t in a], "_b_chars": [t[1] for t in b],
                        "_a_root_idx": next(k for k, t in enumerate(a) if t[0] == a_root[0]),
                        "_b_root_idx": next(k for k, t in enumerate(b) if t[0] == b_root[0]),
                    }
    print(f"  residue: {len(residue_by_key)}")

    keys = list(residue_by_key.keys())
    recs = [residue_by_key[k] for k in keys]
    for i in range(0, len(recs), BATCH):
        chunk = recs[i:i + BATCH]
        char_lists = [c["_a_chars"] + c["_b_chars"] for c in chunk]
        enc = tk(char_lists, is_split_into_words=True, return_tensors="pt", padding=True,
                  truncation=True, max_length=256)
        wids = [enc.word_ids(j) for j in range(len(chunk))]
        enc_d = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            h = model(**enc_d).last_hidden_state.float().cpu().numpy()
        for j, c in enumerate(chunk):
            a_len = len(c["_a_chars"])
            a_wi, b_wi = c["_a_root_idx"], a_len + c["_b_root_idx"]
            word_to_subpos = {}
            for pos, w in enumerate(wids[j]):
                if w is not None and w not in word_to_subpos:
                    word_to_subpos[w] = pos
            ap, bp = word_to_subpos.get(a_wi), word_to_subpos.get(b_wi)
            if ap is None or bp is None:
                continue
            c["a_vec"] = h[j, ap].tolist()
            c["b_vec"] = h[j, bp].tolist()
        if i % (BATCH * 40) == 0:
            print(f"    {i}/{len(recs)}", flush=True)

    scoreable = [(k, c) for k, c in zip(keys, recs) if "a_vec" in c]
    Xr = featurize([c for k, c in scoreable], form_counts)
    proba = clf.predict_proba(Xr[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS])[:, 1]

    new_flips = {k: float(p) for (k, c), p in zip(scoreable, proba) if p >= 0.5}
    print(f"\nNEW predicted BACKWARD (disjoint-span-fixed classifier): {len(new_flips)} / {len(scoreable)}")

    old = json.loads((ROOT / "gold" / "lzh_crossunit_direction_flips.json").read_text(encoding="utf-8"))
    old_keys = {(o["work"], o.get("split", "train"), o["a_text"], o["b_text"]) for o in old}
    # match by (work, a_text, b_text) since old file doesn't carry gi/bi
    new_by_text = {(k[0], residue_by_key[k]["a_text"], residue_by_key[k]["b_text"]): p for k, p in new_flips.items()}
    old_by_text = {(o["work"], o["a_text"], o["b_text"]): o["p_backward"] for o in old}
    still_backward = set(new_by_text) & set(old_by_text)
    newly_forward = set(old_by_text) - set(new_by_text)
    newly_backward = set(new_by_text) - set(old_by_text)
    print(f"old flips: {len(old_by_text)}  new flips: {len(new_by_text)}")
    print(f"  still backward under both: {len(still_backward)}")
    print(f"  WAS backward, NOW forward (retracted): {len(newly_forward)}")
    print(f"  WAS forward, NOW backward (newly added): {len(newly_backward)}")

    fu_kept = [k for k in still_backward if k[1][:1] in ("夫", "今")]
    fu_retracted = [k for k in newly_forward if k[1][:1] in ("夫", "今")]
    print(f"\n夫/今-initial flips: kept backward = {len(fu_kept)}, retracted to forward = {len(fu_retracted)}")

    out = ROOT / "gold" / "lzh_crossunit_direction_flips_disjoint.json"
    out.write_text(json.dumps([{"work": k[0], "a_text": residue_by_key[k]["a_text"],
                                  "b_text": residue_by_key[k]["b_text"], "p_backward": p,
                                  "b_first_form": residue_by_key[k]["b_first_form"]}
                                 for k, p in new_flips.items()], ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
