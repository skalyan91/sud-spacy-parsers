#!/usr/bin/env python3
"""Build the 'refined' corpus variant from the FINAL disjoint-span-fixed direction classifier
(scripts/rescore_residue_disjoint_spans.py's pipeline), with full (work,split,gi,bi) traceability
so the corpus variant can actually be written (the saved *_disjoint.json lacks positional keys,
same limitation as every prior flip file this session). Reuses scripts/analyze_direction_classifier_errors.py's
build_pairs()/side_features() for the training side, and cross_unit_rules.py's own harvest/decide
for residue extraction -- both imported directly rather than reimplemented, to guarantee the exact
same population and features as the already-validated pipeline.

Also re-applies the quotative-frame correction (A ending in 曰 is a comp:obj-shaped quotative
frame, never a genuine backward/mod boundary) as a final safety net, regardless of whether the
refined features already suppress it -- this is a correctness invariant, not a heuristic, and
should be enforced unconditionally.
"""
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
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, "scripts")
import cross_unit_rules as cur
import analyze_direction_classifier_errors as fixed

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKS = {"Analects": re.compile(r"^KR1h0004"), "ZhanguoCe": re.compile(r"^KR2e0003")}

CAT_COLS = fixed.CAT_COLS
BOOL_COLS = fixed.BOOL_COLS
NUM_COLS = fixed.NUM_COLS
SK_COLS = fixed.SK_COLS
BATCH = 32


def featurize(rows, fc):
    out = []
    for c in rows:
        row = {"b_first_upos": c["b_first_upos"],
               "b_first_form": (c["b_first_form"] if fc.get(c["b_first_form"], 0) >= 5 else "OTHER"),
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


def make_pipeline():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("pca", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=20, random_state=0))]), SK_COLS),
    ], remainder="passthrough")
    return Pipeline([("pre", pre), ("rf", RandomForestClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=5, random_state=0, class_weight="balanced"))])


def main():
    print("=== 1. training pairs (disjoint-span-fixed, via analyze_direction_classifier_errors.build_pairs) ===")
    pairs = fixed.build_pairs()
    print(f"n = {len(pairs)}  backward = {sum(p['backward'] for p in pairs)}")

    tk = AutoTokenizer.from_pretrained("SIKU-BERT/sikubert")
    model = AutoModel.from_pretrained("SIKU-BERT/sikubert")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()

    print("=== 2. SikuBERT vectors for training pairs ===")
    for i in range(0, len(pairs), BATCH):
        chunk = pairs[i:i + BATCH]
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
        if i % (BATCH * 20) == 0:
            print(f"    {i}/{len(pairs)}", flush=True)
    pairs = [c for c in pairs if "a_vec" in c]
    print(f"  with vectors: {len(pairs)}")

    print("=== 3. train + CV, final refined classifier ===")
    y = np.array([1 if c["backward"] else 0 for c in pairs])
    form_counts = Counter(c["b_first_form"] for c in pairs)
    X = featurize(pairs, form_counts)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    clf_cv = make_pipeline()
    cv_scores = cross_val_score(clf_cv, X[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS], y, cv=skf, scoring="accuracy")
    print(f"  CV accuracy: {cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}  (majority {100*max(y.mean(),1-y.mean()):.2f}%)")
    clf = make_pipeline()
    clf.fit(X[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS], y)

    print("\n=== 4. residue, WITH (work,split,gi,bi) traceability ===")
    train_conllu = cur.read(str(ROOT / "assets_lzh/SUD_Classical_Chinese-Kyoto/lzh_kyoto-sud-train.relabeled_ext.udep_ruled.punct.conllu"))
    rules, ev = cur.harvest(train_conllu, 0.90, 20)
    back, bev = cur.harvest_backward(train_conllu, 0.90, 20)

    all_groups = {}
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
            all_groups[(work, split)] = sel

    residue_by_key = {}
    for (work, split), groups in all_groups.items():
        for gi, (sids, units) in enumerate(groups):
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
                af = fixed.side_features([t[0] for t in a], {t[0]: t for t in a})
                bf = fixed.side_features([t[0] for t in b], {t[0]: t for t in b})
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
            c["a_vec"] = h[j, ap].tolist() if ap is not None else None
            c["b_vec"] = h[j, bp].tolist() if bp is not None else None
    scoreable_idx = [i for i, c in enumerate(recs) if c.get("a_vec") is not None and c.get("b_vec") is not None]
    Xr = featurize([recs[i] for i in scoreable_idx], form_counts)
    proba = clf.predict_proba(Xr[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS])[:, 1]
    direction_by_key = {}
    for local_i, global_i in enumerate(scoreable_idx):
        direction_by_key[keys[global_i]] = float(proba[local_i])
    n_backward = sum(1 for p in direction_by_key.values() if p >= 0.5)
    print(f"  scored {len(direction_by_key)}/{len(keys)}  predicted backward: {n_backward}")
    print(f"  (coordinator's last reported figure for this exact classifier: 2673 -- sanity-check against that)")

    quotative_count = sum(1 for k, p in direction_by_key.items()
                          if p >= 0.5 and residue_by_key[k]["a_text"].rstrip("：:").endswith("曰"))
    print(f"  of the backward predictions, A ends in 曰 (quotative-frame, will be corrected to forward): {quotative_count}")

    print("\n=== 5. build 'refined' corpus variant (train/dev/test) ===")

    def write_variant():
        out_lines = []
        stats = Counter()
        for (work, split), groups in all_groups.items():
            for gi, (sids, units) in enumerate(groups):
                edges = []
                for bi, (a, b) in enumerate(zip(units, units[1:])):
                    direction, rel, label = cur.decide(a, b, rules, back)
                    if label is not None:
                        edges.append((direction, rel, True)); stats["rule"] += 1
                        continue
                    a_root = next((t for t in a if t[6] == "0"), None)
                    b_root = next((t for t in b if t[6] == "0"), None)
                    in_domain = (a_root is not None and b_root is not None
                                 and a_root[3] in ("VERB", "ADJ") and b_root[3] in ("VERB", "ADJ"))
                    first = next((t for t in b if t[3] != "PUNCT"), b[0])
                    if in_domain and first[1] == "曰":
                        edges.append(("fwd", "parataxis", True)); stats["yue_deterministic"] += 1
                        continue
                    key = (work, split, gi, bi)
                    p_back = direction_by_key.get(key) if in_domain else None
                    is_quotative_frame = (p_back is not None and p_back >= 0.5
                                          and residue_by_key[key]["a_text"].rstrip("：:").endswith("曰"))
                    if p_back is None:
                        edges.append(("fwd", "parataxis", False)); stats["unmerged_or_outdomain"] += 1
                    elif is_quotative_frame:
                        edges.append(("fwd", "parataxis", True)); stats["quotative_frame_corrected"] += 1
                    elif p_back >= 0.5:
                        edges.append(("back", "mod", True)); stats["refined_backward_mod"] += 1
                    else:
                        edges.append(("fwd", "parataxis", True)); stats["refined_forward_parataxis"] += 1
                # split into runs at every False (unmerged/out-of-domain) edge, matching baseline's
                # own --rules-only treatment -- an unmerged boundary is a genuine sentence root
                runs, cu, ce = [], [units[0]], []
                for nxt, e in zip(units[1:], edges):
                    if e[2]:
                        cu.append(nxt); ce.append(e)
                    else:
                        runs.append((cu, ce)); cu, ce = [nxt], []
                runs.append((cu, ce))
                for r_idx, (ru, re_) in enumerate(runs):
                    toks, fb = cur.merge_group(ru, re_)
                    sid = sids[0] + (f"#{r_idx}" if len(runs) > 1 else "")
                    out_lines.append((split, sid, toks))
        return out_lines, stats

    out_lines, stats = write_variant()
    for split in ("train", "dev", "test"):
        out_path = ROOT / f"gold/lzh_crossunit_variant_refined_{split}.conllu"
        rows = [(sid, toks) for sp, sid, toks in out_lines if sp == split]
        with open(out_path, "w", encoding="utf-8") as f:
            for sid, toks in rows:
                f.write(f"# sent_id = {sid}\n")
                f.write("# text = " + "".join(t[1] for t in toks) + "\n")
                for t in toks:
                    f.write("\t".join(t) + "\n")
                f.write("\n")
        print(f"  refined/{split}: wrote {out_path} -- {len(rows)} sentences")
    print(f"  stats: {dict(stats)}")


if __name__ == "__main__":
    main()
