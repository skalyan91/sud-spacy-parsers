#!/usr/bin/env python
"""Graft a `train_arcfactored.py --bertvec` checkpoint into a copy of the checkpoint's own `src`
base, replacing `parser` in-place with `sud.ArcFactoredParser.v1`, and SEAL every weight it reads
-- including BOTH the lemma-vector table (if the checkpoint used `--lemvec`/`--lemvec-dep`) and the
bertvec table (if it used `--bertvec`) -- into the component's own saved bytes. CLAUDE.md hazard 4.

A NEW script, not an edit of `seal_sa_arcfactored.py` -- this task is exploratory research (see
docs/sanskrit-bert-channel.md) and must not touch the tooling any released arm depends on. Same
mechanism, generalised to seal a SECOND table under its own name (`bertvec.npz`, read back by
`ArcFactoredParser._bert_vecs`/`from_disk`, never confused with `lemvec.npz`).

Verify from a COPY under /tmp before trusting it loads at all (hazard 4's own lesson).
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, "scripts")
import seg_code  # noqa: F401
import spacy
import sud_arcfactored_parser  # noqa: F401 -- registers the "sud_arcfactored_parser" factory
import train_arcfactored as tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--base", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ckpt = pathlib.Path(a.checkpoint)
    meta = json.loads((ckpt / "meta.json").read_text())
    a.base = a.base or meta["src"]

    print(f"  base={a.base}  checkpoint={ckpt}  lang={meta['lang']}", flush=True)
    nlp = spacy.load(a.base)
    assert "parser" in nlp.pipe_names, f"{a.base}: no 'parser' pipe to replace"
    parser_idx = nlp.pipe_names.index("parser")
    before, after = nlp.pipe_names[:parser_idx], nlp.pipe_names[parser_idx + 1:]
    print(f"  replacing 'parser' at position {parser_idx}: {before} [parser] {after}", flush=True)

    nlp.remove_pipe("parser")
    nlp.add_pipe("sud_arcfactored_parser", name="parser", before=after[0] if after else None)
    shell = nlp.get_pipe("parser")
    shell.from_disk(ckpt)

    if meta.get("lemvec") or meta.get("lemvec_dep"):
        idx, V = tr.load_lemvec_table(meta["lemvec_table"])
        shell._lemvec_idx, shell._lemvec_V = idx, V.astype("float32")
        print(f"  sealed lemvec table: {meta['lemvec_table']} ({len(idx)} lemmas, dim {V.shape[1]})",
              flush=True)

    if meta.get("bertvec"):
        idx, V = tr.load_lemvec_table(meta["bertvec_table"])
        shell._bertvec_idx, shell._bertvec_V = idx, V.astype("float32")
        print(f"  sealed bertvec table: {meta['bertvec_table']} "
              f"({'SHUFFLED CONTROL' if meta.get('bertvec_shuffled') else 'real'}, "
              f"{len(idx)} lemmas, dim {V.shape[1]})", flush=True)

    assert nlp.pipe_names == before + ["parser"] + after, \
        f"pipeline order changed unexpectedly: {nlp.pipe_names}"

    out = pathlib.Path(a.out)
    nlp.to_disk(out)
    print(f"  saved -> {out}  pipe_names={nlp.pipe_names}", flush=True)


if __name__ == "__main__":
    main()
