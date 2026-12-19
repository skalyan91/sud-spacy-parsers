#!/usr/bin/env python
"""Pre-registered decision rule over out/*_s?.score.json (written by score_en.py).

Real gain = mean(dist test gold-token LAS) - mean(base) >= +1.0 AND every dist seed above every base seed (the lzh rule).
Raw-regime LAS is printed beside it and must not contradict the sign."""
import json
import pathlib
import statistics as st
import sys

d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "out")
for mode in ("gold", "raw"):
    res = {"base": [], "dist": []}
    for f in sorted(d.glob("*_s?.score.json")):
        r = json.load(open(f))
        test = [v for k, v in r.items() if "-test." in k][0]
        res[f.name.split("_")[0]].append(test[mode]["dep_las"])
    print(mode, {k: v for k, v in res.items()}, {k: round(st.mean(v), 2) for k, v in res.items() if v})
    if res["base"] and res["dist"]:
        gain, every = st.mean(res["dist"]) - st.mean(res["base"]), min(res["dist"]) > max(res["base"])
        print(f"  gain {gain:+.2f}; every dist seed above every base seed: {every}" + (f"; REAL GAIN: {gain >= 1.0 and every}" if mode == "gold" else ""))
