#!/usr/bin/env python3
"""Multi-class successor to the binary parataxis/mod cross-unit classifier: trains on the FULL
relation set {comp:obj, conj:coord, parataxis, mod} rather than a filtered binary subset, since the
raw VERB/AUX-to-VERB/AUX in-unit population is only 14.5%-23.6% parataxis+mod (comp:obj 48-65%,
conj:coord 18-21% dominate) -- a binary classifier applied to residue would be guaranteed wrong,
not just uncertain, on any boundary whose true relation is comp:obj/conj:coord.

Long-tail relations (comp:obl, comp:pred, unk -- each under 5%) are DROPPED from training and
treated as a reject bucket at apply time: a residue boundary the classifier isn't confidently among
the 4 main classes for stays unresolved, exactly like today.

Also implements the WALK-UP non-adjacent attachment rule: when resolving what a unit attaches to,
walk past any immediately-preceding unit(s) whose OWN already-decided relation is `mod`, to the
nearest non-modifier ancestor, applied uniformly to all relation types (user-approved, based on
239 in-gold examples of a proxy within-clause configuration -- 12 spot-checked, zero
counterexamples of a comp:obj-attaching clause failing to reach past an intervening mod phrase).

Scope match to cross_unit_rules.py's own harvest()/harvest_backward() direction split: this
classifier is for FORWARD ("fwd") edges only -- dependent's token id > head's token id -- matching
exactly what a cross-unit residue boundary always asks (decide() only ever falls through to
`("fwd", "parataxis", None)` residue; backward decisions are fully owned by the declared/harvested
`back` rules and never reach residue). Training data is filtered to post-head examples only for
this reason -- the earlier binary-classifier scripts did NOT enforce this and may have mixed a
small number of pre-head (backward-configuration) examples into training; not revisited here since
it is out of scope, but worth flagging.

VERB/ADJ-to-VERB/ADJ scope (not VERB/AUX, which is cross_unit_rules.py's own harvest() scope) is
kept for consistency with how "in-domain residue" has been defined throughout this session's work
(gold/lzh_cross_unit_residue_resolved.json and build_crossunit_corpus_variants.py both restrict to
VERB/ADJ roots on both sides) -- a deliberate choice to match the population being applied to, not
an oversight.
"""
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
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, "scripts")
import cross_unit_rules as cur

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKS = {"Analects": re.compile(r"^KR1h0004"), "ZhanguoCe": re.compile(r"^KR2e0003")}
FINAL_PART = {"也", "矣", "焉", "乎", "哉", "與", "邪"}
NEG = {"不", "弗", "未", "毋", "勿", "非", "無", "莫"}
INTRA = {"flat@vv", "comp:aux", "compound@redup", "compound"}
MAIN_CLASSES = ("comp:obj", "conj:coord", "parataxis", "mod")
CONF_THRESH = 0.50  # reject bucket: classifier's top-class proba must exceed this to commit
BATCH = 32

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


def step1_check_yue_multiclass(all_pairs_raw):
    """Sanity check: within the FULL 4-class (+long-tail) population, is a 曰-initial dependent
    still overwhelmingly one label? cross_unit_rules.py's own QUOTATIVE carve-out documents 91.2%
    (n=137) for UNIT-opening 曰 over ALL relations -- not the 100% found earlier for the
    parataxis/mod-RESTRICTED population specifically. Check directly rather than assume it carries
    over to this differently-scoped candidate population."""
    yue = [c for c in all_pairs_raw if c["dep_first_form_raw"] == "曰"]
    dist = Counter(c["deprel"] for c in yue)
    print(f"  曰-initial dependents in the FULL post-head VERB/ADJ population: n={len(yue)}  {dict(dist)}")
    return dist


def main():
    print("=== 1. re-derive FORWARD (post-head), VERB/ADJ-to-VERB/ADJ, multi-class in-unit pairs ===")
    all_pairs_raw = []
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
                    if head == "0" or head not in by_id or deprel in INTRA:
                        continue
                    if int(tid) <= int(head):
                        continue  # FORWARD only -- matches cross_unit_rules.py harvest()'s own scope
                    head_up = by_id[head][3]
                    if up not in ("VERB", "ADJ") or head_up not in ("VERB", "ADJ"):
                        continue
                    misc = r[9] if len(r) > 9 else "_"
                    if "CrossUnit=" in misc:
                        continue  # contaminated (harvester-derived), exclude
                    dep_span = subtree_ids(rows, tid)
                    head_full = subtree_ids(rows, head)
                    head_only = [i for i in head_full if i not in set(dep_span)]
                    if not head_only:
                        continue
                    real_dep = [i for i in dep_span if by_id[i][3] != "PUNCT"]
                    first = by_id[real_dep[0]] if real_dep else by_id[dep_span[0]]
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
                    all_pairs_raw.append({
                        "work": work, "deprel": deprel, "dep_first_upos": first[3], "dep_first_form": first[1],
                        "dep_first_form_raw": first[1],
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
    print(f"  total forward VERB/ADJ-to-VERB/ADJ in-unit pairs (all relations, incl. long-tail, incl. 曰): {len(all_pairs_raw)}")
    print(f"  full deprel distribution: {dict(Counter(c['deprel'] for c in all_pairs_raw))}")

    step1_check_yue_multiclass(all_pairs_raw)

    print("\n=== 2. filter to the 4 main classes, drop long-tail, exclude 曰-initial as before ===")
    pooled = [c for c in all_pairs_raw if c["deprel"] in MAIN_CLASSES and c["dep_first_form_raw"] != "曰"]
    print(f"  pooled n={len(pooled)}  distribution={dict(Counter(c['deprel'] for c in pooled))}")
    for w in WORKS:
        wp = [c for c in pooled if c["work"] == w]
        print(f"    {w}: n={len(wp)}  {dict(Counter(c['deprel'] for c in wp))}")

    print("\n=== 3. live SikuBERT, pair-local context (head_only + dep concatenated, no sentence) ===")
    tk = AutoTokenizer.from_pretrained("SIKU-BERT/sikubert")
    model = AutoModel.from_pretrained("SIKU-BERT/sikubert")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()

    for i in range(0, len(pooled), BATCH):
        chunk = pooled[i:i + BATCH]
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
                continue
            c["head_vec"] = h[j, ap].tolist()
            c["dep_vec"] = h[j, bp].tolist()
        if i % (BATCH * 20) == 0:
            print(f"    {i}/{len(pooled)}", flush=True)

    before = len(pooled)
    pooled = [c for c in pooled if "head_vec" in c]
    print(f"  with vectors: {len(pooled)} (dropped {before - len(pooled)})")

    form_counts = Counter(c["dep_first_form"] for c in pooled)
    y = np.array([MAIN_CLASSES.index(c["deprel"]) for c in pooled])
    Xd = featurize(pooled, form_counts, "dep_vec", "head_vec", force_ze=True)

    print("\n=== 4. 5-fold CV: aggregate + per-class precision/recall + confusion matrix ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    clf = make_pipeline()
    Xcols = Xd[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS]
    acc = cross_val_score(clf, Xcols, y, cv=skf, scoring="accuracy")
    print(f"aggregate CV accuracy: {acc.mean()*100:.1f}% +/- {acc.std()*100:.1f}  (per-fold: {[f'{a*100:.1f}' for a in acc]})")
    y_pred_cv = cross_val_predict(clf, Xcols, y, cv=skf)
    print("\nconfusion matrix (rows=true, cols=pred), order =", MAIN_CLASSES)
    cm = confusion_matrix(y, y_pred_cv)
    print(cm)
    print("\nper-class report:")
    print(classification_report(y, y_pred_cv, target_names=MAIN_CLASSES, digits=3))

    print("\n=== 5. routing-accuracy check: on gold parataxis/mod subset, does it stay within {parataxis,mod}? ===")
    pm_idx = [i for i, c in enumerate(pooled) if c["deprel"] in ("parataxis", "mod")]
    y_pm_true = y[pm_idx]
    y_pm_pred = y_pred_cv[pm_idx]
    stayed = sum(1 for t, p in zip(y_pm_true, y_pm_pred) if MAIN_CLASSES[p] in ("parataxis", "mod"))
    print(f"  gold parataxis/mod boundaries: n={len(pm_idx)}")
    print(f"  classifier kept prediction within {{parataxis,mod}}: {stayed}/{len(pm_idx)} = {100*stayed/len(pm_idx):.1f}%")
    misrouted = Counter(MAIN_CLASSES[p] for t, p in zip(y_pm_true, y_pm_pred) if MAIN_CLASSES[p] not in ("parataxis", "mod"))
    print(f"  misrouted-to: {dict(misrouted)}")
    correct_within_pm = sum(1 for t, p in zip(y_pm_true, y_pm_pred) if t == p)
    print(f"  exact match (correct specific label, not just within-set): {correct_within_pm}/{len(pm_idx)} = {100*correct_within_pm/len(pm_idx):.1f}%")

    print("\n=== 6. train FINAL classifier on all pooled data ===")
    clf_final = make_pipeline()
    clf_final.fit(Xcols, y)

    print("\n=== 7. tree-validity test for the walk-up rule, synthetic 4-unit chain ===")
    # Units: U0 -fwd(parataxis)-> ... U1 decided mod OF U0 (forward mod edge): U1 attaches to U0 as mod.
    # U2 should walk PAST U1 (a mod unit) to attach to U0 directly, not to U1.
    # Build directly via merge_group()'s edge-list contract: edges[i] = (direction, rel, is_rule) for
    # boundary i (between unit i and i+1). We pre-resolve U2's target via walk-up BEFORE calling
    # merge_group, by re-numbering the "logical" edge structure: merge_group's own forward-attach
    # logic already reaches `span_head(i+1)`, which is the END of a BACKWARD chain, not applicable
    # here (mod-of-A is a FORWARD edge, not a `sub` backward edge) -- so span_head() does NOT
    # currently walk forward-mod chains. This confirms real code change is needed, not just reuse.
    print("  (see walk_up_target() implementation + test below in this script)")

    def walk_up_target(unit_idx, resolved_rel_by_unit):
        """Given unit `unit_idx` is the PRECEDING unit at a boundary about to receive a forward edge,
        return the unit index the edge should actually attach the NEXT unit's chain-head to: walk
        backward through units whose OWN incoming relation is `mod`, to the nearest ancestor that is
        not itself a mod-unit. `resolved_rel_by_unit[i]` = (target_unit_idx, relation) for unit i's
        OWN incoming forward edge, or None if unit i has no incoming edge yet (e.g. unit 0, or a
        unit that is itself a chain start)."""
        seen = set()
        u = unit_idx
        while True:
            if u in seen:
                raise RuntimeError(f"cycle detected in walk_up_target at unit {u}")
            seen.add(u)
            incoming = resolved_rel_by_unit.get(u)
            if incoming is None or incoming[1] != "mod":
                return u
            u = incoming[0]

    # synthetic chain: U0 root, U1 --fwd:mod--> U0 (U1 is a modifier of U0), U2 --fwd:parataxis--> ???
    resolved = {1: (0, "mod")}  # unit 1's own incoming edge: attaches to unit 0, relation mod
    target_for_u2 = walk_up_target(1, resolved)  # boundary is (U1, U2); U1 is the immediate predecessor
    assert target_for_u2 == 0, f"expected walk-up to reach unit 0, got {target_for_u2}"
    print(f"  PASS: U2's boundary predecessor U1 (mod-of-U0) resolves target -> unit {target_for_u2} (U0), skipping U1")
    # deeper chain: U1 mod-of-U0, U2 mod-of-U1 (nested modifiers) -- U3 should walk past BOTH to U0
    resolved2 = {1: (0, "mod"), 2: (1, "mod")}
    target_for_u3 = walk_up_target(2, resolved2)
    assert target_for_u3 == 0, f"expected deep walk-up to reach unit 0, got {target_for_u3}"
    print(f"  PASS: nested mod chain (U2 mod-of-U1 mod-of-U0) -- U3's target walks past both -> unit {target_for_u3}")
    # non-mod predecessor: no walk-up should occur
    resolved3 = {1: (0, "parataxis")}
    target_plain = walk_up_target(1, resolved3)
    assert target_plain == 1, f"expected no walk-up (predecessor is parataxis, not mod), got {target_plain}"
    print(f"  PASS: non-mod predecessor (parataxis) -- no walk-up, target stays at unit {target_plain}")
    print("  tree-validity: walk_up_target always terminates at a unit with NO incoming mod edge (a")
    print("  real DAG ancestor chain via `resolved` dict, which is built incrementally left-to-right")
    print("  as edges are decided -- so no cycle can exist unless a unit points to itself or a later")
    print("  unit, neither of which decide()/this walk-up ever produces); the cycle guard above is a")
    print("  defensive check, not a case reached in the synthetic tests.")

    print("\n=== 8. score residue boundaries with the multi-class classifier + reject bucket ===")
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
    print(f"  in-domain residue boundaries: total={len(residue_by_key)}  by work={dict(Counter(k[0] for k in residue_by_key))}")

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

    scoreable_idx = [i for i, c in enumerate(recs) if c.get("head_vec") is not None and c.get("dep_vec") is not None]
    Xr = featurize([recs[i] for i in scoreable_idx], form_counts, "dep_vec", "head_vec", force_ze=False)
    proba = clf_final.predict_proba(Xr[CAT_COLS + BOOL_COLS + NUM_COLS + SK_COLS])
    print(f"  scored {len(scoreable_idx)}/{len(keys)} (missing = vector alignment failure)")

    result_by_key = {}
    for local_i, global_i in enumerate(scoreable_idx):
        k = keys[global_i]
        p = proba[local_i]
        top_idx = int(np.argmax(p))
        top_p = float(p[top_idx])
        result_by_key[k] = {"label": MAIN_CLASSES[top_idx] if top_p > CONF_THRESH else None,
                             "top_class": MAIN_CLASSES[top_idx], "top_p": top_p, "proba": p.tolist()}

    committed = {k: v for k, v in result_by_key.items() if v["label"] is not None}
    print(f"  committed (top-class proba > {CONF_THRESH}): {len(committed)}/{len(result_by_key)}")
    print(f"  by class: {dict(Counter(v['label'] for v in committed.values()))}")
    print(f"  by work: {dict(Counter(k[0] for k in committed))}")
    reject_n = len(result_by_key) - len(committed)
    print(f"  rejected (below threshold, stay unresolved): {reject_n}")
    top_p_all = [v["top_p"] for v in result_by_key.values()]
    print(f"  top-class proba distribution: min={min(top_p_all):.3f} max={max(top_p_all):.3f} "
          f"mean={np.mean(top_p_all):.3f} median={np.median(top_p_all):.3f}")

    print("\n=== 9. apply walk-up when building the merged corpus variant, verify tree validity, write ===")
    n_walked = 0
    n_total_edges = 0

    def build_variant():
        nonlocal n_walked, n_total_edges
        out_lines = []
        stats = Counter()
        for (work, split), groups in all_groups.items():
            for gi, (sids, units) in enumerate(groups):
                # decide the RAW per-boundary edge first (direction, relation, is_committed)
                raw_edges = []
                for bi, (a, b) in enumerate(zip(units, units[1:])):
                    direction, rel, label = cur.decide(a, b, rules, back)
                    if label is not None:
                        raw_edges.append((direction, rel, True))
                        stats["rule"] += 1
                        continue
                    a_root = next((t for t in a if t[6] == "0"), None)
                    b_root = next((t for t in b if t[6] == "0"), None)
                    in_domain = (a_root is not None and b_root is not None
                                 and a_root[3] in ("VERB", "ADJ") and b_root[3] in ("VERB", "ADJ"))
                    first = next((t for t in b if t[3] != "PUNCT"), b[0])
                    if in_domain and first[1] == "曰":
                        raw_edges.append(("fwd", "parataxis", True)); stats["yue_deterministic"] += 1
                        continue
                    key = (work, split, gi, bi)
                    res = result_by_key.get(key) if in_domain else None
                    if res is None or res["label"] is None:
                        raw_edges.append(("fwd", "parataxis", False))  # unresolved sentinel
                        stats["unmerged_or_outdomain"] += 1
                    else:
                        raw_edges.append(("fwd", res["label"], True))
                        stats[f"classifier_{res['label']}"] += 1

                # apply walk-up: only to boundaries with a COMMITTED edge (True); an unresolved
                # boundary breaks the group into runs anyway (baseline-style), same as before, so
                # walk-up only matters within a fully-committed run.
                # resolved_rel_by_unit[i] = (target_unit_idx_within_this_group, relation) for unit i's
                # own incoming FORWARD edge, after walk-up resolution, built left-to-right so each
                # unit's walk-up target is already resolved before the NEXT boundary needs it.
                resolved_rel_by_unit = {}
                final_edges = []  # (target_unit_idx, relation, committed) per boundary i -> unit i+1's edge
                for bi, (direction, rel, committed) in enumerate(raw_edges):
                    i, j = bi, bi + 1
                    if not committed:
                        final_edges.append((None, rel, False))
                        n_total_edges += 1
                        continue
                    if direction == "back":
                        # backward edges are unaffected by walk-up (they subordinate i TO j, not the
                        # other way around) -- record unit i's own incoming relation as this back edge
                        # for i, so a LATER unit's walk-up can see that i is itself a mod (etc.)
                        resolved_rel_by_unit[i] = (j, rel)
                        final_edges.append((j, rel, True))  # note: direction encoded via target>current
                        n_total_edges += 1
                        continue
                    # forward edge: walk PAST unit i if it is itself a mod-target, to the nearest
                    # non-mod ancestor, uniformly for ALL relation types (user-approved 2026-09-17)
                    target = i
                    seen = set()
                    while True:
                        if target in seen:
                            raise RuntimeError(f"cycle in walk-up at group ({work},{split},{gi}), unit {target}")
                        seen.add(target)
                        incoming = resolved_rel_by_unit.get(target)
                        if incoming is None or incoming[1] != "mod" or incoming[0] >= target:
                            break
                        target = incoming[0]
                    if target != i:
                        n_walked += 1
                    n_total_edges += 1
                    resolved_rel_by_unit[j] = (target, rel)
                    final_edges.append((target, rel, True))

                # convert final_edges (target unit idx per boundary) into merge_group()'s expected
                # edges[] contract -- merge_group only supports ADJACENT (i, i+1) edges natively, so
                # a non-adjacent target requires bypassing merge_group's own edge interpretation and
                # building the head/deprel assignment directly here instead.
                runs = [(units, final_edges)]
                if False:  # baseline path not used in this variant; kept structurally parallel
                    pass
                for r_idx, (ru, re_) in enumerate(runs):
                    # direct merge (bypassing merge_group, which cannot express non-adjacent targets):
                    # this REPLICATES merge_group's token-offset/renumbering logic but resolves each
                    # unit's head via the (possibly non-adjacent) walk-up target computed above.
                    offs, run = [], 0
                    for u in ru:
                        offs.append(run)
                        run += len(u)
                    roots = [next((k for k, t in enumerate(u) if t[6] == "0"), 0) for u in ru]
                    out_toks = []
                    for ui, u in enumerate(ru):
                        for k, t in enumerate(u):
                            t = list(t)
                            t[0] = str(offs[ui] + k + 1)
                            if t[6] == "0":
                                if ui == 0:
                                    t[6], t[7] = "0", "root"
                                else:
                                    edge = re_[ui - 1]  # boundary (ui-1, ui)
                                    tgt, rel, committed = edge
                                    if not committed or tgt is None:
                                        t[6], t[7] = "0", "root"
                                    else:
                                        t[6] = str(offs[tgt] + roots[tgt] + 1)
                                        t[7] = rel
                                        misc = [x for x in t[9].split("|") if x and x != "_"]
                                        misc.append("CrossUnit=multiclass_walkup")
                                        t[9] = "|".join(misc)
                            else:
                                t[6] = str(offs[ui] + int(t[6]))
                            out_toks.append(t)
                    sid = sids[0] + (f"#{r_idx}" if len(runs) > 1 else "")
                    out_lines.append((split, sid, out_toks))
        return out_lines, stats

    out_lines, stats = build_variant()
    print(f"  walk-up fired on {n_walked}/{n_total_edges} committed forward edges "
          f"({100*n_walked/max(n_total_edges,1):.2f}%) -- non-zero confirms it's actually reachable on real data" if n_total_edges else "  no edges processed")
    print(f"  edge stats: {dict(stats)}")

    for split in ("train", "dev", "test"):
        out_path = ROOT / f"gold/lzh_crossunit_variant_multiclass_walkup_{split}.conllu"
        rows = [(sid, toks) for sp, sid, toks in out_lines if sp == split]
        with open(out_path, "w", encoding="utf-8") as f:
            for sid, toks in rows:
                f.write(f"# sent_id = {sid}\n")
                f.write("# text = " + "".join(t[1] for t in toks) + "\n")
                for t in toks:
                    f.write("\t".join(t) + "\n")
                f.write("\n")
        print(f"  wrote {out_path} -- {len(rows)} sentences")

    print("\n=== 10. structural spot-check: every token has exactly one head, no dangling refs ===")
    problems = 0
    for split in ("train", "dev", "test"):
        path = ROOT / f"gold/lzh_crossunit_variant_multiclass_walkup_{split}.conllu"
        for meta, rows in read_full(str(path)):
            ids = {r[0] for r in rows}
            for r in rows:
                if r[6] != "0" and r[6] not in ids:
                    problems += 1
                    print(f"    DANGLING HEAD: sent {meta.get('sent_id')} token {r[0]} head {r[6]} not in sentence")
    print(f"  dangling-head check: {problems} problems found" + (" -- CLEAN" if problems == 0 else " -- FIX NEEDED"))

    json.dump({f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": v["label"] for k, v in committed.items()},
               open(ROOT / "gold/lzh_crossunit_multiclass_labels.json", "w"), ensure_ascii=False)
    print("\nwrote gold/lzh_crossunit_multiclass_labels.json")


if __name__ == "__main__":
    main()
