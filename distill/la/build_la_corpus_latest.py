#!/usr/bin/env python
"""Rebuild the la parser corpus with every NON-LLM annotation step the repo has, into a NEW tagged directory.

WHAT THE SHIPPED PARSER TRAINED ON (scripts/train_la_lemvec.sh; docs/latin.md):
    train  corpus_la_ext_macron/la_ittbproiel-sud-train.relabeled_ext.macron.spacy   (586 604 tokens; augmenter renders it)
    dev    corpus_la_ext_union/dev            (plain.spacy + macron.spacy; checkpoint selection)
    test   corpus_la_ext/la_ittbproiel-sud-test.relabeled_ext.spacy                   (plain; the combined test, 54 897 tokens)
all converted from assets_la/la_ittbproiel-sud-{split}.relabeled_ext[.macron].conllu  (ITTB + PROIEL + Perseus, 10 Aug 2026).

WHAT IS NEWER. `apply_udep_rules.py` (the derived-rule residue commits, `.udep_ruled`) was run for fa/lzh/ja/en
but `udep_residue_audit.TREEBANKS` has NO `la` entry, so la was never ruled although 2.26 % of its train tokens are
still `udep`. The English-only steps (relabel_vnrulings, fix_verb_agreement, resolve_udep) do not apply to Latin.
This script runs the SAME audit and rewrite on la (no LLM; DEPREL is the only column that changes), writing under
OUT only. It never touches assets_la/.

    .venv/bin/python distill/la/build_la_corpus_latest.py --out distill/la/corpus_la_ruled_20261031 [--dry-run]

Rules are derived from the macron TRAIN file and applied to train/dev/test, plain and macron alike (the plain and
macron files differ in FORM only, so the same (head UPOS, dep UPOS, lemma) signatures fire; checked below).
"""
import argparse
import collections
import importlib.util
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_deprels(path):
    out = []
    for line in open(path, encoding="utf8"):
        c = line.rstrip("\n").split("\t")
        if len(c) >= 10 and c[0].isdigit():
            out.append((c[1], c[3], c[6], c[7]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="assets_la")
    ap.add_argument("--prefix", default="la_ittbproiel-sud")
    ap.add_argument("--out", default="distill/la/corpus_la_ruled_20261031")
    ap.add_argument("--min-committed", type=int, default=20)
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    aur = load("apply_udep_rules")
    src, out = ROOT / a.src, ROOT / a.out
    train = src / f"{a.prefix}-train.relabeled_ext.macron.conllu"
    rules = aur.derive_rules(train, a.min_committed, a.threshold)
    print(f"{len(rules)} rules derived from {train.name}")
    if not a.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    report = {}
    for split in ("train", "dev", "test"):
        for style in ("", ".macron"):
            p = src / f"{a.prefix}-{split}.relabeled_ext{style}.conllu"
            dst = out / f"{a.prefix}-{split}.relabeled_ext{style}.udep_ruled.conllu"
            applied, _ = aur.rewrite(p, rules, str(dst), a.dry_run)
            n = sum(applied.values())
            report[(split, style)] = n
            tot = len(read_deprels(p))
            ud = sum(1 for _f, _u, _h, d in read_deprels(p) if d == "udep" or d.startswith("udep@"))
            print(f"{split:5s}{style or '.plain':8s} tokens {tot:7d}  udep {ud:6d}  committed by rule {n:6d} "
                  f"({100 * n / tot:.2f} % of tokens)")
            if not a.dry_run:   # token-level diff against the shipped-arm file
                old, new = read_deprels(p), read_deprels(dst)
                assert len(old) == len(new)
                diff = collections.Counter((o[3], n_[3]) for o, n_ in zip(old, new) if o[3] != n_[3])
                assert sum(diff.values()) == n, (sum(diff.values()), n)
                print("      top changes:", diff.most_common(5))
                if style == "" or True:
                    subprocess.run([sys.executable, "-m", "spacy", "convert", str(dst), str(out), "--converter", "conllu",
                                    "-n", "10"], check=True, capture_output=True)
    if a.dry_run:
        return
    print("converted to .spacy beside the CoNLL-U; dev union = plain.spacy + macron.spacy in a dev/ folder:")
    dev = out / "dev"
    dev.mkdir(exist_ok=True)
    for style, nm in (("", "plain"), (".macron", "macron")):
        src_f = out / f"{a.prefix}-dev.relabeled_ext{style}.udep_ruled.spacy"
        (dev / f"{nm}.spacy").write_bytes(src_f.read_bytes())
    print("done:", out)


if __name__ == "__main__":
    main()
