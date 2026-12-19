#!/usr/bin/env python3
"""Forward-vs-backward DIRECTION classifier for lzh cross-unit residue boundaries.

Reframes the problem the direction-bug fix uncovered: over the clean in-unit population
(Analects+Zhanguo Ce, VERB/ADJ-headed, parataxis/mod), direction alone almost perfectly predicts
the relation (forward ~99% parataxis, backward 100% mod, n=1923, zero exceptions) -- so the real
open question for residue is not "parataxis vs mod" but "does this boundary belong in the forward
population (A precedes B, A is the governor) or the backward one (A precedes B, but A is the
DEPENDENT/subordinate of B)". Features are framed around fixed linear roles A (earlier unit) / B
(later unit) rather than head/dep, since which one is dependent is exactly what this predicts.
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
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, "scripts")
import cross_unit_rules as cur

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKS = {"Analects": re.compile(r"^KR1h0004"), "ZhanguoCe": re.compile(r"^KR2e0003")}
FINAL_PART = {"也", "矣", "焉", "乎", "哉", "與", "邪"}
NEG = {"不", "弗", "未", "毋", "勿", "非", "無", "莫"}
# cross_unit_rules.py's own closed-class backward triggers, for the agreement check
DECLARED_BACK = set(cur.DECLARED_ANTECEDENT) | set(cur.DECLARED_CONSEQUENT)  # 若/苟/縱/雖, 故

CAT_COLS = ["b_first_upos", "b_first_form"]
BOOL_COLS = ["a_has_subj", "a_has_neg", "a_has_yi", "a_ends_final_particle",
             "b_has_subj", "b_has_neg", "b_has_yi", "b_ends_close_quote"]
NUM_COLS = ["a_len", "b_len", "token_distance"]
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


def side_features(rows_span, by_id):
    """rows_span: sorted token-id list for one side's own span (already role-neutral)."""
    toks = [by_id[i] for i in rows_span]
    real = [t for t in toks if t[3] != "PUNCT"]
    first = real[0] if real else toks[0]
    root_id = rows_span[0]  # not used for role, just for has_subj lookup below
    has_neg = any(t[1] in NEG for t in toks)
    has_yi = "以" in "".join(t[1] for t in toks) and first[1] != "以"
    ends_final = toks[-1][1] in FINAL_PART if toks else False
    ends_close_quote = toks[-1][1] == "」" if toks else False
    return {"first_upos": first[3], "first_form": first[1], "len": len(toks),
            "has_neg": has_neg, "has_yi": has_yi, "ends_final_particle": ends_final,
            "ends_close_quote": ends_close_quote}


def read_full(path):
    sents, cur_, meta = [], [], {}
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line:
            if cur_:
                sents.append((meta, cur_))
            cur_, meta = [], {}
        elif line.startswith("#"):
            if "=" in line:
                k, v = line[1:].split("=", 1)
                meta[k.strip()] = v.strip()
        else:
            f = line.split("\t")
            if "-" not in f[0] and "." not in f[0]:
                cur_.append(f)
    if cur_:
        sents.append((meta, cur_))
    return sents


def make_pipeline():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("pca", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=20, random_state=0))]), SK_COLS),
    ], remainder="passthrough")
    return Pipeline([("pre", pre), ("rf", RandomForestClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=5, random_state=0, class_weight="balanced"))])


def featurize(rows, form_counts):
    def bucket(f):
        return f if form_counts.get(f, 0) >= 5 else "OTHER"
    out = []
    for c in rows:
        row = {"b_first_upos": c["b_first_upos"], "b_first_form": bucket(c["b_first_form"]),
               "a_len": c["a_len"], "b_len": c["b_len"], "token_distance": c["token_distance"],
               "a_has_subj": int(c["a_has_subj"]), "a_has_neg": int(c["a_has_neg"]),
               "a_has_yi": int(c["a_has_yi"]), "a_ends_final_particle": int(c["a_ends_final_particle"]),
               "b_has_subj": int(c["b_has_subj"]), "b_has_neg": int(c["b_has_neg"]),
               "b_has_yi": int(c["b_has_yi"]), "b_ends_close_quote": int(c["b_ends_close_quote"])}
        diff = np.array(c["b_vec"]) - np.array(c["a_vec"])
        for i, v in enumerate(diff):
            row[f"sk{i}"] = v
        out.append(row)
    return pd.DataFrame(out)


def main():
    print("=== 1. build A/B-role training pairs (BOTH directions), clean gold-only ===")
    pairs = []
    for work, rx in WORKS.items():
        for split in ("train", "dev", "test"):
            path = ROOT / f"assets_lzh/SUD_Classical_Chinese-Kyoto/lzh_kyoto-sud-{split}.relabeled_ext.udep_ruled.punct.conllu"
            for meta, rows in read_full(str(path)):
                sid = meta.get("sent_id", "")
                if not rx.match(sid) or "_title" in sid:
                    continue
                by_id = {r[0]: r for r in rows}
                for r in rows:
                    tid, up, head, deprel = r[0], r[3], r[6], r[7]
                    if head == "0" or head not in by_id or deprel not in ("parataxis", "mod"):
                        continue
                    head_up = by_id[head][3]
                    if up not in ("VERB", "ADJ") or head_up not in ("VERB", "ADJ"):
                        continue
                    misc = r[9] if len(r) > 9 else "_"
                    if "CrossUnit=" in misc:
                        continue
                    dep_span = subtree_ids(rows, tid)
                    head_full = subtree_ids(rows, head)
                    dep_set = set(dep_span)
                    head_only = [i for i in head_full if i not in dep_set]
                    if not head_only:
                        continue
                    backward = int(tid) < int(head)   # A (earlier) IS the dependent
                    if backward:
                        a_span, b_span = dep_span, head_only
                    else:
                        a_span, b_span = head_only, dep_span
                    b_real = [i for i in b_span if by_id[i][3] != "PUNCT"]
                    b_first_form_check = by_id[b_real[0]][1] if b_real else by_id[b_span[0]][1]
                    if b_first_form_check == "曰" and not backward:
                        continue  # 曰-quotative deterministic rule, out of scope (matches prior work)
                    af = side_features(a_span, by_id)
                    bf = side_features(b_span, by_id)
                    a_root = a_span[0] if not backward else tid  # a's own root token id for subj check
                    b_root = b_span[0] if backward else tid
                    # direct-subj must check against the SIDE's own root, not span[0] (span[0] is
                    # the leftmost token by id, not necessarily the syntactic root for head_only,
                    # since head_only can be non-contiguous). Use the real root ids we already have.
                    a_root_id = tid if backward else head
                    b_root_id = head if backward else tid
                    a_has_subj = any(by_id[i][6] == a_root_id and by_id[i][7] in ("subj", "subj@pass") for i in a_span)
                    b_has_subj = any(by_id[i][6] == b_root_id and by_id[i][7] in ("subj", "subj@pass") for i in b_span)
                    pairs.append({
                        "backward": backward, "deprel": deprel,
                        "a_len": af["len"], "a_has_subj": a_has_subj, "a_has_neg": af["has_neg"],
                        "a_has_yi": af["has_yi"], "a_ends_final_particle": af["ends_final_particle"],
                        "b_first_upos": bf["first_upos"], "b_first_form": bf["first_form"],
                        "b_len": bf["len"], "b_has_subj": b_has_subj, "b_has_neg": bf["has_neg"],
                        "b_has_yi": bf["has_yi"], "b_ends_close_quote": bf["ends_close_quote"],
                        "token_distance": abs(int(tid) - int(head)),
                        "_a_chars": [by_id[i][1] for i in a_span], "_b_chars": [by_id[i][1] for i in b_span],
                        "_a_root_idx": a_span.index(a_root_id), "_b_root_idx": b_span.index(b_root_id),
                    })
    dist = Counter(c["backward"] for c in pairs)
    print(f"  n={len(pairs)}  forward={dist[False]}  backward={dist[True]}")
    print(f"  majority baseline: {100*max(dist.values())/len(pairs):.2f}%")

    print("\n=== 2. pair-local SikuBERT context (A tokens + B tokens, no surrounding sentence) ===")
    tk = AutoTokenizer.from_pretrained("SIKU-BERT/sikubert")
    model = AutoModel.from_pretrained("SIKU-BERT/sikubert")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()
    BATCH = 32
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
    before = len(pairs)
    pairs = [c for c in pairs if "a_vec" in c]
    print(f"  with vectors: {len(pairs)} (dropped {before - len(pairs)})")

    print("\n=== 3. train + CV, direction classifier ===")
    y = np.array([1 if c["backward"] else 0 for c in pairs])
    form_counts = Counter(c["b_first_form"] for c in pairs)
    X = featurize(pairs, form_counts)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    clf_cv = make_pipeline()
    scores = cross_val_score(clf_cv, X[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS], y, cv=skf, scoring="accuracy")
    print(f"  CV accuracy: {scores.mean()*100:.2f}% +/- {scores.std()*100:.2f}")
    print(f"  majority baseline: {100*max(np.mean(y), 1-np.mean(y)):.2f}%")

    y_pred = cross_val_predict(clf_cv, X[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS], y, cv=skf)
    # agreement with the existing narrow lexical rule
    lexical_says_back = np.array([1 if c["b_first_form"] in DECLARED_BACK else 0 for c in pairs])
    print(f"\n  lexical-caught subset (B opens with {sorted(DECLARED_BACK)}): n={lexical_says_back.sum()}")
    if lexical_says_back.sum():
        sub = lexical_says_back == 1
        agree = (y_pred[sub] == y[sub]).mean()
        clf_says_back_rate = y_pred[sub].mean()
        print(f"    true backward rate: {y[sub].mean()*100:.1f}%  classifier predicts backward: {clf_says_back_rate*100:.1f}%  agreement with gold: {agree*100:.1f}%")
    not_caught = lexical_says_back == 0
    print(f"  NOT lexically caught: n={not_caught.sum()}")
    print(f"    true backward rate: {y[not_caught].mean()*100:.1f}%  classifier predicts backward: {y_pred[not_caught].mean()*100:.1f}%")
    print(f"    of these, classifier-predicted-backward AND actually backward (real recovery, not just noise): {((y_pred==1)&(y==1)&not_caught).sum()}")
    print(f"    classifier-predicted-backward AND actually forward (false positive): {((y_pred==1)&(y==0)&not_caught).sum()}")

    clf = make_pipeline()
    clf.fit(X[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS], y)
    print("  final classifier trained on all data")

    print("\n=== 4. apply to residue ===")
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
                    "_a_chars": [t[1] for t in a], "_b_chars": [t[1] for t in b],
                    "_a_root_idx": next(k for k, t in enumerate(a) if t[0] == a_root[0]),
                    "_b_root_idx": next(k for k, t in enumerate(b) if t[0] == b_root[0]),
                    "a_text": "".join(t[1] for t in a), "b_text": "".join(t[1] for t in b),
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
    proba_back = clf.predict_proba(Xr[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS])[:, 1]
    direction_by_key = {}
    for local_i, global_i in enumerate(scoreable_idx):
        k = keys[global_i]
        direction_by_key[k] = float(proba_back[local_i])
    print(f"  scored {len(direction_by_key)}/{len(keys)}")

    flips = [(k, p) for k, p in direction_by_key.items() if p >= 0.5]
    print(f"  predicted BACKWARD (p>=0.5): {len(flips)} / {len(direction_by_key)}")
    lexical_flips = [(k, p) for k, p in flips if residue_by_key[k]["b_first_form"] in DECLARED_BACK]
    novel_flips = [(k, p) for k, p in flips if residue_by_key[k]["b_first_form"] not in DECLARED_BACK]
    print(f"    of which B opens with an already-known lexical trigger: {len(lexical_flips)}")
    print(f"    NOVEL (B opens with something NOT in the lexical set): {len(novel_flips)}")
    novel_openers = Counter(residue_by_key[k]["b_first_form"] for k, p in novel_flips)
    print(f"    novel flip B-openers (top 15): {novel_openers.most_common(15)}")

    (ROOT / "gold" / "lzh_crossunit_direction_flips.json").write_text(json.dumps(
        [{"work": k[0], "split": k[1], "p_backward": p, "b_first_form": residue_by_key[k]["b_first_form"],
          "a_text": residue_by_key[k]["a_text"], "b_text": residue_by_key[k]["b_text"]}
         for k, p in sorted(flips, key=lambda kp: -kp[1])], ensure_ascii=False, indent=1), encoding="utf-8")
    print("  wrote gold/lzh_crossunit_direction_flips.json")

    print("\n=== 5. build direction-aware corpus variant ===")

    def write_variant(name):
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
                    # Hand-review correction: A ending in 曰 (故曰/皆曰/bare 曰/etc.) is a quotative
                    # frame -- B is the QUOTED CONTENT (comp:obj-shaped), not a clause A modifies.
                    # This pipeline only emits parataxis/mod, so don't invent a comp:obj edge here --
                    # just don't mislabel these as `mod`; treat as ordinary forward/parataxis.
                    is_quotative_frame = (p_back is not None and p_back >= 0.5
                                          and residue_by_key[key]["a_text"].rstrip("：:").endswith("曰"))
                    if p_back is None:
                        edges.append(("fwd", "parataxis", False)); stats["unmerged_or_outdomain"] += 1
                    elif is_quotative_frame:
                        edges.append(("fwd", "parataxis", True)); stats["quotative_frame_corrected"] += 1
                    elif p_back >= 0.5:
                        edges.append(("back", "mod", True)); stats["direction_backward_mod"] += 1
                    else:
                        edges.append(("fwd", "parataxis", True)); stats["direction_forward_parataxis"] += 1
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

    out_lines, stats = write_variant("direction")
    for split in ("train", "dev", "test"):
        out_path = ROOT / f"gold/lzh_crossunit_variant_direction_{split}.conllu"
        rows = [(sid, toks) for sp, sid, toks in out_lines if sp == split]
        with open(out_path, "w", encoding="utf-8") as f:
            for sid, toks in rows:
                f.write(f"# sent_id = {sid}\n")
                f.write("# text = " + "".join(t[1] for t in toks) + "\n")
                for t in toks:
                    f.write("\t".join(t) + "\n")
                f.write("\n")
        print(f"  direction/{split}: wrote {out_path} -- {len(rows)} sentences")
    print(f"  stats: {dict(stats)}")


if __name__ == "__main__":
    main()
