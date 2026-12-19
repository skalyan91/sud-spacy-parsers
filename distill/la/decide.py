#!/usr/bin/env python
"""Apply the pre-registered decision rule to distill/la/logs/*_s?.score.

Real gain = mean(dist test LAS) - mean(base test LAS) >= +1.0 AND every dist seed above every base seed (the lzh rule, fixed in advance).
Test LAS is the line for the *test* corpus (second line of each .score file)."""
import json
import pathlib
import statistics as st
import sys

d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "distill/la/logs")
res = {"base": [], "dist": []}
for f in sorted(d.glob("*_s?.score")):
    arm = f.name.split("_")[0]
    lines = [l for l in f.read_text().splitlines() if "dep_las" in l]
    if len(lines) < 2:
        continue
    res[arm].append(json.loads(lines[-1][lines[-1].index("{"):])["dep_las"])   # last = test
for k, v in res.items():
    print(k, v, "mean", round(st.mean(v), 2) if v else None)
if res["base"] and res["dist"]:
    gain = st.mean(res["dist"]) - st.mean(res["base"])
    every = min(res["dist"]) > max(res["base"])
    print(f"gain {gain:+.2f}; every dist seed above every base seed: {every}; REAL GAIN: {gain >= 1.0 and every}")
