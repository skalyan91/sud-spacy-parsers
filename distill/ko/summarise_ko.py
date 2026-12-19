#!/usr/bin/env python
"""Apply the decision rule fixed in advance to out/{base,dist}_s{0,1,2}.score.json (run in the pod's /workspace/sud).
Real gain = mean(dist test LAS) - mean(base test LAS) >= +1.0 AND min(dist) > max(base)."""
import json, statistics as st
T = "ko_gsd-sud-test.relabeled_ext.spacy"; D = "ko_gsd-sud-dev.relabeled_ext.spacy"
for split in (T, D):
    v = {a: [json.load(open(f"out/{a}_s{s}.score.json"))[split]["dep_las"] for s in range(3)] for a in ("base", "dist")}
    print(split, {a: (v[a], round(st.mean(v[a]), 2)) for a in v})
    if split == T:
        gap = st.mean(v["dist"]) - st.mean(v["base"])
        print(f"gap {gap:+.2f}; every dist above every base: {min(v['dist']) > max(v['base'])}; REAL GAIN: {gap >= 1.0 and min(v['dist']) > max(v['base'])}")
