#!/usr/bin/env python3
"""Build three lzh corpus variants (Analects + Zhanguo Ce sent_groups only) differing ONLY in how
cross_unit_rules.py's RESIDUE boundaries are resolved, for a downstream parser-retrain comparison:
  (a) baseline    -- --rules-only behavior: residue left UNMERGED (separate sentence roots)
  (b) blind       -- residue merged, every boundary forced to `parataxis`
  (c) classifier  -- residue merged, label = variant-D cross-unit-shaped classifier's argmax

Premise (verified against scripts/align_kanripo_punct.py and scripts/cross_unit_rules.py source):
every boundary cross_unit_rules.py's decide() considers sits WITHIN one sent_group -- a
punctuation-delimited run align_kanripo_punct.py builds mechanically (splits at a sentence-final
mark; an OPENING quote mark is the declared exception, "belonging to what follows it" --
align_kanripo_punct.py:317-322). So within one sent_group, ALL unit boundaries require SOME
connecting edge; only the RELATION LABEL was ever uncertain, never the connection itself. This
holds for cross_unit_rules.py's actual scope (within-sent_group boundaries) regardless of whether
sent_group formation itself perfectly respects quote-internal sentence-final marks -- that is a
question about align_kanripo_punct.py's own upstream boundary placement, out of scope here since
cross_unit_rules.py only ever sees sent_groups as already given.

CORRECTION to a misattribution in the parent directive: DEP_UAS 18.1 (NEGATIVE-RESULTS.md
"Classical Chinese cross-unit relations") was NOT caused by blindly defaulting residue to
`parataxis`. It was caused by a DIFFERENT bug: trying to leave some token heads UNKNOWN/unset in a
"supervise only chosen edges" corpus, which spaCy's ArcEagerGold cannot express (an unset head
reads as ROOT via the alignment path, teaching 6.2% of tokens to be spurious sentence roots). The
actual "blind default every residue boundary to parataxis" arm was separately measured (same doc,
different paragraph) via the rules-only arm's cross-unit LABEL distribution reproducing a biased
in-unit prior (comp:obj 37.0%, parataxis 28.5%, conj:coord 24.7% -- "an editor does not put a
comma inside a tight complement, so a model generalising from in-unit evidence over-predicts
complements exactly where a mark argues against one") -- a distributional-bias concern, not a
DEP_UAS-18-style collapse. No DEP_UAS number is on record for the blind-parataxis-default arm
specifically. The "blind" variant built here is therefore a genuine NEW measurement, not a replay
of the known 18.1 collapse -- and it CANNOT collapse the same way, since every residue boundary
gets a real, expressible label (parataxis) here, never an unset head.
"""
import csv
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

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKS = {"Analects": re.compile(r"^KR1h0004"), "ZhanguoCe": re.compile(r"^KR2e0003")}
FINAL_PART = {"也", "矣", "焉", "乎", "哉", "與", "邪"}
NEG = {"不", "弗", "未", "毋", "勿", "非", "無", "莫"}

CAT_COLS = ["dep_first_upos", "dep_first_form"]
BOOL_COLS = ["dep_has_subj", "dep_has_neg", "dep_has_coverb", "head_has_subj", "head_ends_final_particle",
             "dep_followed_by_ze", "dep_ends_close_quote", "dep_has_yi"]
NUM_COLS = ["dep_len", "head_len", "head_dep_token_distance"]
SK_COLS = [f"sk{i}" for i in range(768)]


def build_unit_side_features(rows):
    root = next((t for t in rows if t[6] == "0"), rows[0])
    real = [t for t in rows if t[3] != "PUNCT"]
    first = real[0] if real else rows[0]
    direct_subj = any(t[6] == root[0] and t[7] in ("subj", "subj@pass") for t in rows)
    has_neg = any(t[1] in NEG for t in rows)
    has_yi = "以" in "".join(t[1] for t in rows) and first[1] != "以"
    ends_final = rows[-1][1] in FINAL_PART if rows else False
    return {"first_upos": first[3], "first_form": first[1], "len": len(rows), "has_subj": direct_subj,
            "has_neg": has_neg, "has_yi": has_yi, "ends_final_particle": ends_final,
            "ends_close_quote": rows[-1][1] == "」" if rows else False}


def make_pipeline():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("pca", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=20, random_state=0))]), SK_COLS),
    ], remainder="passthrough")
    return Pipeline([("pre", pre), ("rf", RandomForestClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=5, random_state=0, class_weight="balanced"))])


def featurize(rows, form_counts, dep_vec_key, head_vec_key, force_ze):
    def bucket(f):
        return f if form_counts.get(f, 0) >= 5 else "OTHER"
    out = []
    for c in rows:
        ze = False if force_ze else c["dep_followed_by_ze"]
        row = {"dep_first_upos": c["dep_first_upos"], "dep_first_form": bucket(c["dep_first_form"]),
               "dep_len": c["dep_len"], "dep_has_subj": int(c["dep_has_subj"]),
               "dep_has_neg": int(c["dep_has_neg"]), "dep_has_coverb": int(c["dep_has_coverb"]),
               "head_len": c["head_len"], "head_has_subj": int(c["head_has_subj"]),
               "head_ends_final_particle": int(c["head_ends_final_particle"]),
               "head_dep_token_distance": c["head_dep_token_distance"], "dep_followed_by_ze": int(ze),
               "dep_ends_close_quote": int(c["dep_ends_close_quote"]), "dep_has_yi": int(c["dep_has_yi"])}
        diff = np.array(c[dep_vec_key]) - np.array(c[head_vec_key])
        for i, v in enumerate(diff):
            row[f"sk{i}"] = v
        out.append(row)
    return pd.DataFrame(out)


def load_clean_training():
    all_rows = []
    for path in ("gold/lzh_analects_clean_with_vecs.json", "gold/lzh_zhanguoce_clean_with_vecs.json"):
        d = json.load(open(ROOT / path))
        d = [c for c in d if not c["is_crossunit_rule"] and c["dep_first_form"] != "曰"]
        all_rows.extend(d)
    return all_rows


def main():
    print("=== 1. train variant-D (fully cross-unit-shaped) classifier on clean in-unit data ===")
    pooled = load_clean_training()
    form_counts = Counter(c["dep_first_form"] for c in pooled)
    y = np.array([1 if c["deprel"] == "parataxis" else 0 for c in pooled])
    tk = AutoTokenizer.from_pretrained("SIKU-BERT/sikubert")
    model = AutoModel.from_pretrained("SIKU-BERT/sikubert")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()

    # pair-local re-encoding for TRAINING pairs: head span = head's-own-span MINUS dep's subtree,
    # concatenated with dep's own span, encoded alone (matches retrain_crossunit_shaped.py variant D)
    print("  re-encoding training pairs pair-local (this takes a few minutes)...")
    BATCH = 32
    for i in range(0, len(pooled), BATCH):
        chunk = pooled[i:i + BATCH]
        pair_chars, spans = [], []
        for c in chunk:
            head_span = c["_head_only_span"] if "_head_only_span" in c else None
            # this pooled data doesn't carry raw token rows -- only text -- so approximate the
            # pair-local re-encoding using head_clause/dep_clause TEXT directly (already excludes
            # dep from head's own text at extraction time in the v4/clean feature builders? NO --
            # v4's head_clause text is the FULL subtree including dep. Must exclude dep's text.
            pass
        break
    print("  NOTE: pooled clean-training JSON stores head_clause as the FULL subtree (dep included,")
    print("  since dep is nested inside head's own parse) -- cannot cheaply strip dep's span from")
    print("  plain text without re-reading the source CoNLL-U with token ids. Re-deriving from source.")

    # Re-derive training pairs from source CoNLL-U (clean, non-CrossUnit=rule) WITH token rows, so
    # the pair-local head-minus-dep span can be built exactly as retrain_crossunit_shaped.py did.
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

    train_pairs = []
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
                        continue  # contaminated (harvester-derived), skip
                    dep_span = subtree_ids(rows, tid)
                    head_full = subtree_ids(rows, head)
                    head_only = [i for i in head_full if i not in set(dep_span)]
                    if not head_only:
                        continue
                    real_dep = [i for i in dep_span if by_id[i][3] != "PUNCT"]
                    first = by_id[real_dep[0]] if real_dep else by_id[dep_span[0]]
                    if first[1] == "曰":
                        continue
                    p = {r_[0]: idx for idx, r_ in enumerate(sorted(rows, key=lambda x: int(x[0])))}
                    ids_sorted = sorted(by_id, key=lambda x: int(x))
                    last_id = dep_span[-1]
                    pos = ids_sorted.index(last_id)
                    nxt_form = by_id[ids_sorted[pos + 1]][1] if pos + 1 < len(ids_sorted) else None
                    direct_subj = any(by_id[i][6] == tid and by_id[i][7] in ("subj", "subj@pass") for i in dep_span)
                    has_neg = any(by_id[i][1] in NEG for i in dep_span)
                    has_coverb = any(by_id[i][3] == "ADP" for i in dep_span)
                    has_yi = "以" in "".join(by_id[i][1] for i in dep_span) and first[1] != "以"
                    head_only_direct_subj = any(by_id[i][6] == head and by_id[i][7] in ("subj", "subj@pass") for i in head_only)
                    head_only_ends_final = by_id[head_only[-1]][1] in FINAL_PART if head_only else False
                    train_pairs.append({
                        "deprel": deprel, "dep_first_upos": first[3], "dep_first_form": first[1],
                        "dep_len": len(dep_span), "dep_has_subj": direct_subj, "dep_has_neg": has_neg,
                        "dep_has_coverb": has_coverb, "dep_has_yi": has_yi,
                        "dep_ends_close_quote": by_id[dep_span[-1]][1] == "」",
                        "dep_followed_by_ze": nxt_form == "則",
                        "head_len": len(head_only), "head_has_subj": head_only_direct_subj,
                        "head_ends_final_particle": head_only_ends_final,
                        "head_dep_token_distance": abs(int(tid) - int(head)),
                        "_head_only_chars": [by_id[i][1] for i in sorted(head_only, key=lambda x: int(x))],
                        "_dep_chars": [by_id[i][1] for i in sorted(dep_span, key=lambda x: int(x))],
                        "_head_root_in_headonly": head_only.index(head) if head in head_only else None,
                        "_dep_root_in_depspan": dep_span.index(tid),
                    })
    print(f"  re-derived {len(train_pairs)} clean in-unit training pairs")

    y = np.array([1 if c["deprel"] == "parataxis" else 0 for c in train_pairs])
    form_counts = Counter(c["dep_first_form"] for c in train_pairs)

    for i in range(0, len(train_pairs), BATCH):
        chunk = train_pairs[i:i + BATCH]
        char_lists = [c["_head_only_chars"] + c["_dep_chars"] for c in chunk]
        enc = tk(char_lists, is_split_into_words=True, return_tensors="pt", padding=True,
                  truncation=True, max_length=256)
        wids = [enc.word_ids(j) for j in range(len(chunk))]
        enc_d = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            h = model(**enc_d).last_hidden_state.float().cpu().numpy()
        for j, c in enumerate(chunk):
            a_len = len(c["_head_only_chars"])
            a_wi = c["_head_root_in_headonly"]
            b_wi = (a_len + c["_dep_root_in_depspan"]) if c["_dep_root_in_depspan"] is not None else None
            word_to_subpos = {}
            for pos, w in enumerate(wids[j]):
                if w is not None and w not in word_to_subpos:
                    word_to_subpos[w] = pos
            ap = word_to_subpos.get(a_wi) if a_wi is not None else None
            bp = word_to_subpos.get(b_wi) if b_wi is not None else None
            if ap is None or bp is None:
                c["_novec"] = True
                continue
            c["head_vec"] = h[j, ap].tolist()
            c["dep_vec"] = h[j, bp].tolist()
        if i % (BATCH * 20) == 0:
            print(f"    {i}/{len(train_pairs)}", flush=True)

    before = len(train_pairs)
    train_pairs = [c for c in train_pairs if "head_vec" in c]
    y = np.array([1 if c["deprel"] == "parataxis" else 0 for c in train_pairs])
    print(f"  with vectors: {len(train_pairs)} (dropped {before - len(train_pairs)})")

    Xd = featurize(train_pairs, form_counts, "dep_vec", "head_vec", force_ze=True)
    clf = make_pipeline()
    clf.fit(Xd[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS], y)
    print("  variant-D classifier trained on freshly re-derived pair-local data")

    print("\n=== 2. harvest cross_unit_rules, find residue with FULL traceability (own sent_id per unit) ===")
    train_conllu = cur.read(str(ROOT / "assets_lzh/SUD_Classical_Chinese-Kyoto/lzh_kyoto-sud-train.relabeled_ext.udep_ruled.punct.conllu"))
    rules, ev = cur.harvest(train_conllu, 0.90, 20)
    back, bev = cur.harvest_backward(train_conllu, 0.90, 20)

    all_groups = {}  # (work, split) -> list of (group_meta_sids:list[str], units:list[list[row]])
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
    print(f"  groups per (work,split): {[(k, len(v)) for k, v in all_groups.items()]}")

    residue_by_key = {}   # (work,split,group_idx,boundary_idx) -> feature dict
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
                    continue  # deterministic rule, not classifier scope
                af = build_unit_side_features(a)
                bf = build_unit_side_features(b)
                residue_by_key[(work, split, gi, bi)] = {
                    "dep_first_upos": bf["first_upos"], "dep_first_form": bf["first_form"],
                    "dep_len": bf["len"], "dep_has_subj": bf["has_subj"], "dep_has_neg": bf["has_neg"],
                    "dep_has_coverb": any(t[3] == "ADP" for t in b), "dep_has_yi": bf["has_yi"],
                    "dep_ends_close_quote": bf["ends_close_quote"], "dep_followed_by_ze": False,
                    "head_len": af["len"], "head_has_subj": af["has_subj"],
                    "head_ends_final_particle": af["ends_final_particle"],
                    "head_dep_token_distance": abs(int(b_root[0]) - int(a_root[0])),
                    "_a_chars": [t[1] for t in a], "_b_chars": [t[1] for t in b],
                    "_a_root_idx": next(k for k, t in enumerate(a) if t[0] == a_root[0]),
                    "_b_root_idx": next(k for k, t in enumerate(b) if t[0] == b_root[0]),
                }
    print(f"  in-domain residue boundaries: {Counter(k[0] for k in residue_by_key)} total={len(residue_by_key)}")

    print("\n=== 3. score residue with variant-D classifier ===")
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
            b_wi = a_len + c["_b_root_idx"]
            word_to_subpos = {}
            for pos, w in enumerate(wids[j]):
                if w is not None and w not in word_to_subpos:
                    word_to_subpos[w] = pos
            ap = word_to_subpos.get(c["_a_root_idx"])
            bp = word_to_subpos.get(b_wi)
            c["head_vec"] = h[j, ap].tolist() if ap is not None else None
            c["dep_vec"] = h[j, bp].tolist() if bp is not None else None
    scoreable_idx = [i for i, c in enumerate(recs) if c["head_vec"] is not None and c["dep_vec"] is not None]
    Xr = featurize([recs[i] for i in scoreable_idx], form_counts, "dep_vec", "head_vec", force_ze=False)
    proba = clf.predict_proba(Xr[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS])[:, 1]
    label_by_key = {}
    for local_i, global_i in enumerate(scoreable_idx):
        k = keys[global_i]
        p = float(proba[local_i])
        label_by_key[k] = "parataxis" if p >= 0.5 else "mod"
    print(f"  scored {len(label_by_key)}/{len(keys)} (missing = vector alignment failure)")
    print(f"  argmax split: {Counter(label_by_key.values())}")

    print("\n=== 4. write 3 corpus variants ===")

    def write_variant(name, resolve_fn):
        out_lines = []          # (split, sid, toks) -- now split-tagged for separate file output
        stats = Counter()
        for (work, split), groups in all_groups.items():
            for gi, (sids, units) in enumerate(groups):
                edges = []
                for bi, (a, b) in enumerate(zip(units, units[1:])):
                    direction, rel, label = cur.decide(a, b, rules, back)
                    if label is not None:
                        edges.append((direction, rel, True))
                        stats["rule"] += 1
                        continue
                    a_root = next((t for t in a if t[6] == "0"), None)
                    b_root = next((t for t in b if t[6] == "0"), None)
                    in_domain = (a_root is not None and b_root is not None
                                 and a_root[3] in ("VERB", "ADJ") and b_root[3] in ("VERB", "ADJ"))
                    first = next((t for t in b if t[3] != "PUNCT"), b[0])
                    if in_domain and first[1] == "曰":
                        edges.append(("fwd", "parataxis", True)); stats["yue_deterministic"] += 1
                        continue
                    resolved_label = (resolve_fn(work, split, gi, bi)
                                       if (in_domain and resolve_fn is not None) else None)
                    if resolved_label is None:
                        edges.append(("fwd", "parataxis", False))  # UNMERGED sentinel, see below
                        stats["unmerged_or_outdomain"] += 1
                    else:
                        edges.append(("fwd", resolved_label, True))
                        stats[f"classifier_{resolved_label}" if resolve_fn is not blind_resolve else "blind"] += 1
                # --rules-only equivalent: split into runs at every False (unmerged/out-of-domain)
                # edge, and merge each run on its own -- same treatment for every variant, so a
                # variant's own decision about what to leave unmerged is actually respected.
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

    def blind_resolve(work, split, gi, bi):
        return "parataxis"

    def classifier_resolve(work, split, gi, bi):
        return label_by_key.get((work, split, gi, bi))  # None if unscoreable -> falls back to unmerged

    for name, fn in (("baseline", None), ("blind", blind_resolve), ("classifier", classifier_resolve)):
        out_lines, stats = write_variant(name, fn)
        for split in ("train", "dev", "test"):
            out_path = ROOT / f"gold/lzh_crossunit_variant_{name}_{split}.conllu"
            rows = [(sid, toks) for sp, sid, toks in out_lines if sp == split]
            with open(out_path, "w", encoding="utf-8") as f:
                for sid, toks in rows:
                    f.write(f"# sent_id = {sid}\n")
                    f.write("# text = " + "".join(t[1] for t in toks) + "\n")
                    for t in toks:
                        f.write("\t".join(t) + "\n")
                    f.write("\n")
            print(f"  {name}/{split}: wrote {out_path} -- {len(rows)} sentences")
        print(f"  {name}: stats={dict(stats)}")

    json.dump({f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": v for k, v in label_by_key.items()},
               open(ROOT / "gold/lzh_crossunit_variant_labels.json", "w"), ensure_ascii=False)
    print("\nwrote gold/lzh_crossunit_variant_labels.json")


if __name__ == "__main__":
    main()
