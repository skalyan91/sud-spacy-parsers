#!/usr/bin/env python
"""Graft `models/sa_arcfactored_full` into a copy of the released sa base, replacing `parser`
in-place with `sud.ArcFactoredParser.v1`, and SEAL every weight it reads (including the lemma-
vector table, a repo-relative path at build time) into the component's own saved bytes -- CLAUDE.md
hazard 4. Verify from a COPY under /tmp before trusting it loads at all (hazard 4's own lesson).
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, "scripts")
import seg_code  # noqa: F401
import spacy
from sud_joint_reading import JointReading
from sud_morph_pair import MorphPair
import sud_arcfactored_parser  # noqa: F401 -- registers the "sud_arcfactored_parser" factory
import train_arcfactored as tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/sa_arcfactored_full")
    ap.add_argument("--base", default="")
    ap.add_argument("--out", default="training_sa_arcfactored_graft")
    ap.add_argument("--morph-pair", default="",
                    help="a .npz from train_morph_pair.py (scale already tuned) to seal in as well")
    ap.add_argument("--joint-reading", default="",
                    help="a .npz from sa_joint/export.py, sealed in INSTEAD of --morph-pair")
    ap.add_argument("--root-penalty", type=float, default=0.0,
                    help="cost of each root at decoding. Tune it on joined sentences too: single ones alone want it infinite")
    ap.add_argument("--tagger", default="",
                    help="a sealed sa_tagger dir (seal_sa_tagger.py): inserted before the parser, and the joint reading model reads it")
    ap.add_argument("--clause-bounds", default="",
                    help="a sealed sa_clause_bounds dir (seal_sa_tagger.py): inserted after the tagger; the parser reads its boundaries")
    ap.add_argument("--cb-alpha", type=float, default=0.0, help="charge per expected sentence boundary an arc crosses (needs --clause-bounds)")
    ap.add_argument("--valency", action="store_true", help="one subj/comp:obj/comp:pred/comp:aux per head, comp:obl once per case; keeper by tree")
    a = ap.parse_args()
    if (a.cb_alpha) and not a.clause_bounds:
        raise SystemExit("--cb-alpha needs --clause-bounds")
    if a.joint_reading and a.morph_pair:
        raise SystemExit("--joint-reading replaces --morph-pair; give one")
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
    # `add_pipe` runs the registered factory (an EMPTY shell -- see ArcFactoredParser's own
    # docstring) and does ALL of spaCy's bookkeeping correctly (nlp._components, nlp.config both
    # "nlp.pipeline" and "components"); populating that exact tracked object afterwards, rather
    # than hand-splicing pipeline internals, is the only part of this that needs to be careful.
    nlp.add_pipe("sud_arcfactored_parser", name="parser", before=after[0] if after else None)
    shell = nlp.get_pipe("parser")
    shell.from_disk(ckpt)
    if meta.get("lemvec") or meta.get("lemvec_dep"):
        idx, V = tr.load_lemvec_table(meta["lemvec_table"])
        shell._lemvec_idx, shell._lemvec_V = idx, V.astype("float32")
        print(f"  sealed lemvec table: {meta['lemvec_table']} ({len(idx)} lemmas, dim {V.shape[1]})",
              flush=True)

    if a.root_penalty:
        shell.meta["root_penalty"] = a.root_penalty
    if a.morph_pair:
        mp = MorphPair.from_disk(a.morph_pair)
        if mp.labels != meta["labels"]:
            raise SystemExit("morph_pair label order differs from that of the checkpoint")
        if not mp.scale:
            raise SystemExit("morph_pair scale is 0: it would be sealed in and never used")
        shell.morph_pair = mp
        shell.meta["morph_pair"] = {"source": pathlib.Path(a.morph_pair).name, "scale": mp.scale}
        print(f"  sealed morph_pair: {a.morph_pair} (scale {mp.scale})", flush=True)

    if a.tagger:
        import sa_tagger  # noqa: F401 -- registers sa_tagger / sa_clause_bounds
        nlp.add_pipe("sa_tagger", before="parser").from_disk(a.tagger)
        shell.meta["reading_pipe"] = "sa_tagger"
        before = before + ["sa_tagger"]
        print(f"  sa_tagger from {a.tagger} ({len(nlp.get_pipe('sa_tagger').labels)} readings)", flush=True)
    if a.clause_bounds:
        import sa_tagger  # noqa: F401
        nlp.add_pipe("sa_clause_bounds", before="parser").from_disk(a.clause_bounds)
        before = before + ["sa_clause_bounds"]
        if not (meta.get("corr") or meta.get("clb")) and not a.cb_alpha:
            raise SystemExit("--clause-bounds with nothing that reads it")
    if a.cb_alpha:
        shell.meta["cb_alpha"], shell.meta["cb_floor"] = a.cb_alpha, 0.0
    if (meta.get("corr") or meta.get("clb")) and not a.clause_bounds:
        raise SystemExit("this checkpoint reads predicted clause boundaries (meta corr/clb): give --clause-bounds")
    if a.valency:
        shell.meta["valency"] = {"penalty": None, "rounds": 5, "choose": "tree"}
    rp = shell.meta.get("reading_pipe", "morphologizer")
    if a.joint_reading:
        jr = JointReading.from_disk(a.joint_reading)
        if jr.labels != meta["labels"] or jr.readings != list(nlp.get_pipe(rp).labels):
            raise SystemExit(f"joint reading model: label order differs from that of the checkpoint or of {rp}")
        shell.joint = jr
        shell.meta["joint_reading"] = {"source": pathlib.Path(a.joint_reading).name}
        print(f"  sealed joint reading model: {a.joint_reading}", flush=True)

    assert nlp.pipe_names == before + ["parser"] + after, \
        f"pipeline order changed unexpectedly: {nlp.pipe_names}"

    # The base brings its own scores; the parse ones, and with a joint model POS and FEATS too, are not ours.
    from gold_tok_corpus import NormCorpus
    ex = list(NormCorpus(meta["corpus"]["dev"], gold_preproc=True)(nlp))
    scores = nlp.evaluate(ex)
    nlp.meta["performance"] = {k: v for k, v in scores.items() if k != "speed" and not k.startswith(("token_", "sents_"))}
    print("  dev, sealed pipeline: UAS %.2f LAS %.2f" % (100 * scores["dep_uas"], 100 * scores["dep_las"]), flush=True)

    out = pathlib.Path(a.out)
    nlp.to_disk(out)
    print(f"  saved -> {out}  pipe_names={nlp.pipe_names}", flush=True)


if __name__ == "__main__":
    main()
