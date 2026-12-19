#!/usr/bin/env python3
"""Evaluate baseline + the 6 run-splitting-bug-fixed cross-unit variants, 3 seeds each, on their
own matched test sets (--gold-preproc), and report mean+-sd, per-seed values, and sign-consistency
of every variant against baseline on UAS/LAS/mod F/parataxis F."""
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv/bin/python3")
VARIANTS = ["baseline", "blind", "classifier", "direction", "refined", "refined_t60", "refined_t70"]
OUT_DIR = Path("/tmp/crossunit_fix_logs")
OUT_DIR.mkdir(exist_ok=True)


def run_eval(variant, seed):
    model = ROOT / f"training_lzh_crossunit_{variant}_s{seed}" / "model-best"
    test = ROOT / f"corpus_lzh_crossunit_exp/lzh_crossunit_variant_{variant}_test.spacy"
    out = OUT_DIR / f"eval_{variant}_s{seed}.json"
    subprocess.run([PY, "-m", "spacy", "evaluate", str(model), str(test),
                     "--code", "scripts/seg_code.py", "--gold-preproc", "--output", str(out)],
                    cwd=ROOT, capture_output=True, text=True, check=True)
    d = json.loads(out.read_text())
    per = d.get("dep_las_per_type", {})
    return {
        "uas": 100 * d["dep_uas"],
        "las": 100 * d["dep_las"],
        "parataxis_f": 100 * per.get("parataxis", {}).get("f", 0.0),
        "mod_f": 100 * per.get("mod", {}).get("f", 0.0),
    }


def mean_sd(xs):
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def main():
    results = {}
    for variant in VARIANTS:
        print(f"=== evaluating {variant} ===", file=sys.stderr)
        seeds = [run_eval(variant, s) for s in (0, 1, 2)]
        results[variant] = seeds
        for m in ("uas", "las", "parataxis_f", "mod_f"):
            vals = [s[m] for s in seeds]
            mu, sd = mean_sd(vals)
            print(f"  {m:12s} {mu:6.2f} +/- {sd:5.2f}   per-seed: {[round(v,2) for v in vals]}")

    json.dump(results, open(OUT_DIR / "all_results.json", "w"), indent=1)

    print("\n\n=== FULL TABLE ===")
    header = f"{'variant':14s} " + "".join(f"{m:>16s}" for m in ("UAS", "LAS", "mod F", "parataxis F"))
    print(header)
    for variant in VARIANTS:
        seeds = results[variant]
        row = f"{variant:14s} "
        for m in ("uas", "las", "mod_f", "parataxis_f"):
            vals = [s[m] for s in seeds]
            mu, sd = mean_sd(vals)
            row += f"{mu:7.2f}+/-{sd:4.2f}  "
        print(row)

    print("\n=== SIGN-CONSISTENCY vs baseline (parataxis F) ===")
    base_vals = [s["parataxis_f"] for s in results["baseline"]]
    for variant in VARIANTS[1:]:
        vals = [s["parataxis_f"] for s in results[variant]]
        diffs = [v - b for v, b in zip(vals, base_vals)]
        signs = set(1 if d > 0 else (-1 if d < 0 else 0) for d in diffs)
        consistent = len(signs) == 1 and 0 not in signs
        direction = "variant > baseline" if all(d > 0 for d in diffs) else (
                    "variant < baseline" if all(d < 0 for d in diffs) else "MIXED")
        print(f"  {variant:14s} diffs={[round(d,2) for d in diffs]}  {direction}  "
              f"sign-consistent={consistent}")

    print("\n=== SIGN-CONSISTENCY vs baseline (mod F) ===")
    base_vals = [s["mod_f"] for s in results["baseline"]]
    for variant in VARIANTS[1:]:
        vals = [s["mod_f"] for s in results[variant]]
        diffs = [v - b for v, b in zip(vals, base_vals)]
        signs = set(1 if d > 0 else (-1 if d < 0 else 0) for d in diffs)
        consistent = len(signs) == 1 and 0 not in signs
        direction = "variant > baseline" if all(d > 0 for d in diffs) else (
                    "variant < baseline" if all(d < 0 for d in diffs) else "MIXED")
        print(f"  {variant:14s} diffs={[round(d,2) for d in diffs]}  {direction}  "
              f"sign-consistent={consistent}")


if __name__ == "__main__":
    main()
