#!/usr/bin/env python
"""Apply the fixed-in-advance rules to what run_sa_distill.sh wrote.

    report_sa.py gate  OUT_DIR     headroom gate:  teacher_s{0,1,2} vs student_s{0,1,2}
    report_sa.py final OUT_DIR     decision rule:  dist_s{0,1,2}    vs base_s{0,1,2}

Per run it reads `meta.json` (DEV LAS of the saved epoch: the loop was run with the dev corpus as its "test",
so the saved epoch is chosen on dev) and `<dir>.test.log` (LAS from the --eval-ckpt pass on the real test).
Exit status: 0 pass, 3 fail, 2 incomplete.
"""
import json, pathlib, re, statistics as st, sys

mode, out = sys.argv[1], pathlib.Path(sys.argv[2])
A, B = ("teacher", "student") if mode == "gate" else ("dist", "base")


def run(arm, s):
    d = out / f"{arm}_s{s}"
    try:
        dev = json.loads((d / "meta.json").read_text())["las"]
        test = [float(x) for x in re.findall(r"LAS ([0-9.]+)", (out / f"{arm}_s{s}.test.log").read_text())][-1]
        return dev, test
    except Exception:
        return None


R = {arm: [run(arm, s) for s in (0, 1, 2)] for arm in (A, B)}
for arm in (A, B):
    print(arm, [None if r is None else (round(r[0], 2), round(r[1], 2)) for r in R[arm]], "(dev LAS, test LAS)")
if any(r is None for v in R.values() for r in v):
    print("INCOMPLETE"); sys.exit(2)
dev = {k: [r[0] for r in v] for k, v in R.items()}
tst = {k: [r[1] for r in v] for k, v in R.items()}
if mode == "gate":
    gap = st.mean(dev[A]) - st.mean(dev[B])
    ok = gap >= 3.0 and min(dev[A]) >= max(dev[B]) + 1.0
    print(f"headroom gate: teacher dev {st.mean(dev[A]):.2f} - student dev {st.mean(dev[B]):.2f} = {gap:+.2f}  "
          f"(need >= +3.00 and min teacher seed >= max student seed + 1.0): {'PASS' if ok else 'ABORT'}")
else:
    gap = st.mean(tst[A]) - st.mean(tst[B])
    ok = gap >= 1.0 and min(tst[A]) > max(tst[B])
    print(f"test LAS: distilled {st.mean(tst[A]):.2f} - baseline {st.mean(tst[B]):.2f} = {gap:+.2f}  "
          f"(need >= +1.00 and every distilled seed above every baseline seed): {'REAL GAIN' if ok else 'NOT DEMONSTRATED'}")
    print(f"dev  LAS (selection set): {st.mean(dev[A]):.2f} vs {st.mean(dev[B]):.2f}")
sys.exit(0 if ok else 3)
