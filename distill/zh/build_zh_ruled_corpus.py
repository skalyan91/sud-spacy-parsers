#!/usr/bin/env python
"""Rebuild the zh TRADITIONAL treebank under scripts/apply_udep_rules.py's rule pass, WITHOUT any LLM call,
into a NEW directory, and report the token-level diff against the corpus the shipped arm trained on.

Why: apply_udep_rules.py's TREEBANKS table derives the zh rules from GSDSimp only, and its output
(`*.udep_ruled.conllu`) exists only for GSDSimp. The shipped zh 0.3.0 arm trained on the TRADITIONAL
relabeled_ext corpus with no rule pass. Here the same audit (scripts/udep_residue_audit.audit, thresholds 20 /
0.90 as the script's defaults) is derived from the traditional TRAIN split and applied to train/dev/test.
Nothing under assets_zh/ is written; the output is distill/zh/corpus_zh_trad_udepruled/ (conllu + .spacy).

    .venv/bin/python distill/zh/build_zh_ruled_corpus.py
"""
import importlib.util
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCR = ROOT / "scripts"
sys.path.insert(0, str(SCR))


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCR / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


apply = load("apply_udep_rules")
SRC = ROOT / "assets_zh/SUD_Chinese-GSD"
OUT = ROOT / "distill/zh/corpus_zh_trad_udepruled"
OUT.mkdir(exist_ok=True)
rules = apply.derive_rules(SRC / "zh_gsd-sud-train.relabeled_ext.conllu", 20, 0.90)
print(len(rules), "rules:", rules)


def cells(p):
    out = []
    for line in pathlib.Path(p).read_text(encoding="utf8").split("\n"):
        c = line.split("\t")
        if len(c) >= 10 and "-" not in c[0] and "." not in c[0]:
            out.append(c)
    return out


for split in ("train", "dev", "test"):
    src = SRC / f"zh_gsd-sud-{split}.relabeled_ext.conllu"
    dst = OUT / f"zh_gsd-sud-{split}.relabeled_ext.udep_ruled.conllu"
    applied, _ = apply.rewrite(src, rules, str(dst), False)
    a, b = cells(src), cells(dst)
    changed = [(x[1], x[7], y[7]) for x, y in zip(a, b) if x[7] != y[7]]
    heads = sum(x[6] != y[6] for x, y in zip(a, b))
    print(f"{split}: {len(a)} tokens, {len(changed)} DEPREL changes ({100*len(changed)/len(a):.3f} %), head changes {heads}", changed[:12])
    subprocess.run([sys.executable, "-m", "spacy", "convert", str(dst), str(OUT), "--converter", "conllu", "-n", "10"],
                   check=True, capture_output=True)
print("wrote", OUT)
