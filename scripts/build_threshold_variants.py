#!/usr/bin/env python3
"""Build threshold-filtered corpus variants from the already-scored refined classifier's residue
predictions (gold/lzh_crossunit_direction_flips_disjoint.json), WITHOUT re-running the expensive
classifier retrain / SikuBERT residue encoding again: re-derives residue with (work,split,gi,bi)
traceability via cross_unit_rules.py's own harvest/decide (fast, no SikuBERT needed), then matches
each residue boundary to its already-computed p_backward by (work, a_text, b_text). 2658/2673
matches are unique by this key (15 collisions, <1%, acceptable for a threshold sweep).

Thresholds: 0.6 and 0.7. Same quotative-frame safety net as every prior variant."""
import json
import pathlib
import re
import sys
from collections import Counter

sys.path.insert(0, "scripts")
import cross_unit_rules as cur

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKS = {"Analects": re.compile(r"^KR1h0004"), "ZhanguoCe": re.compile(r"^KR2e0003")}


def main():
    print("=== load already-scored flips ===")
    flips = json.loads((ROOT / "gold/lzh_crossunit_direction_flips_disjoint.json").read_text(encoding="utf-8"))
    by_text = {}
    for f in flips:
        by_text[(f["work"], f["a_text"], f["b_text"])] = f["p_backward"]
    print(f"  {len(flips)} flips, {len(by_text)} unique (work,a_text,b_text) keys")

    print("=== re-derive residue with (work,split,gi,bi) traceability (harvest/decide only, no SikuBERT) ===")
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
    matched, unmatched = 0, 0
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
                a_text = "".join(t[1] for t in a)
                b_text = "".join(t[1] for t in b)
                p_back = by_text.get((work, a_text, b_text))
                if p_back is not None:
                    matched += 1
                else:
                    unmatched += 1
                residue_by_key[(work, split, gi, bi)] = {"a_text": a_text, "p_back": p_back}
    print(f"  residue: {len(residue_by_key)}  matched to a flip score: {matched}  unmatched (never flipped by refined clf): {unmatched}")
    n_backward_recovered = sum(1 for v in residue_by_key.values() if v["p_back"] is not None and v["p_back"] >= 0.5)
    print(f"  sanity: matched entries with p_back>=0.5: {n_backward_recovered} (should be close to 2673, minus the ~21 quotative-corrected)")

    print("\n=== build threshold variants ===")

    def write_variant(name, threshold):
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
                    rk = residue_by_key.get(key) if in_domain else None
                    p_back = rk["p_back"] if rk else None
                    is_quotative_frame = (p_back is not None and p_back >= threshold
                                          and rk["a_text"].rstrip("：:").endswith("曰"))
                    if not in_domain:
                        # OUT OF THE CLASSIFIER'S DOMAIN ENTIRELY (not VERB/ADJ-headed on both
                        # sides) -- this must stay UNMERGED, matching every other variant's
                        # "unmerged_or_outdomain" treatment (False = separate sentence root, same
                        # as the deployed baseline). BUG FOUND AND FIXED 2026-09-19: the first
                        # version of this script folded this case into the below-threshold branch
                        # and force-merged it as parataxis, silently changing the treatment of
                        # 2332 boundaries that have nothing to do with the threshold sweep at all
                        # -- confounding t60/t70 against every prior variant. Confirmed by the
                        # fact "below_threshold_parataxis" (8202 at t70) exceeded the total
                        # residue count (6550), which is only possible if out-of-domain boundaries
                        # were being counted in it.
                        edges.append(("fwd", "parataxis", False)); stats["unmerged_or_outdomain"] += 1
                    elif p_back is None or p_back < threshold:
                        # in-domain, but the classifier's own score doesn't clear this threshold
                        # (never flipped at all, or flipped but below the raised bar) -- merged as
                        # parataxis, matching every other variant's treatment of a residue boundary
                        # the classifier does not call backward.
                        edges.append(("fwd", "parataxis", True)); stats["below_threshold_parataxis"] += 1
                    elif is_quotative_frame:
                        edges.append(("fwd", "parataxis", True)); stats["quotative_frame_corrected"] += 1
                    else:
                        edges.append(("back", "mod", True)); stats["above_threshold_mod"] += 1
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

    for name, threshold in (("t60", 0.6), ("t70", 0.7)):
        out_lines, stats = write_variant(name, threshold)
        for split in ("train", "dev", "test"):
            out_path = ROOT / f"gold/lzh_crossunit_variant_refined_{name}_{split}.conllu"
            rows = [(sid, toks) for sp, sid, toks in out_lines if sp == split]
            with open(out_path, "w", encoding="utf-8") as f:
                for sid, toks in rows:
                    f.write(f"# sent_id = {sid}\n")
                    f.write("# text = " + "".join(t[1] for t in toks) + "\n")
                    for t in toks:
                        f.write("\t".join(t) + "\n")
                    f.write("\n")
            print(f"  {name}/{split}: wrote {out_path} -- {len(rows)} sentences")
        print(f"  {name} stats: {dict(stats)}")


if __name__ == "__main__":
    main()
