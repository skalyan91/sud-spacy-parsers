#!/usr/bin/env python
"""Phase 1 of the DCS-epic annotation project (`docs/../.claude-sf/plans/declarative-coalescing-
flamingo.md`): turn raw DCS chapter text into SILVER CoNLL-U via the existing `sa` spaCy pipeline
-- tokenise/tag/bootstrap-parse only. Jev-based parsing is a separate piece of work, not attempted
here.

Usage:
    .venv/bin/python scripts/annotate_dcs_epic.py <dcs-chapter-glob> --out <output-dir>

Example (the Bālakāṇḍa pilot slice -- mind the comma+space in DCS's own filenames, e.g.
"Rāmāyaṇa-0015-Rām, Bā, 16-1084.conllu"; a shell glob with an escaped comma does NOT match it,
because the comma is preceded by a SPACE, not the hyphen a naive `*-Bā,*` pattern assumes -- this
script therefore takes the glob as a single quoted argument and resolves it in Python):

    .venv/bin/python scripts/annotate_dcs_epic.py \\
        'assets_dcs/dcs/data/conllu/files/Rāmāyaṇa/*Bā, *.conllu' \\
        --out assets_dcs_silver/pilot_balakanda

For each matching chapter file, every sentence's own `# text` (DCS's own raw sandhied surface --
NOT its pre-split MWT token forms) is run through the assembled `sa` pipeline ONE SENTENCE AT A
TIME (`sud_arcfactored_parser.py`'s own docstring: no sentence-internal resegmentation, so a whole
chapter fed in one call would be parsed as a single flat span). Output mirrors the input filename,
one file per input chapter, in `--out`.
"""
import argparse
import collections
import glob
import importlib
import importlib.util
import pathlib
import re
import sys
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
PKGDIR = REPO / "build_sud/sa/sa_sud_vedic_ufal_dcs-0.4.2/sa_sud_vedic_ufal_dcs"
MODEL_DIR = PKGDIR / "sa_sud_vedic_ufal_dcs-0.4.2"


def load_pipeline():
    """Load the sa v0.4.2 wheel per the pattern CLAUDE.md/this session already verified (import
    every `.py` the packaged wheel bundles as its own custom-pipe code, THEN `spacy.load` it, to
    dodge spaCy's E893 "unregistered architecture/tokenizer/factory" error) -- with one deliberate
    deviation: `sud_arcfactored_parser.py` and `clause_parser.py` are loaded from THIS repo's
    `scripts/` directory instead of the packaged wheel's own (older, pre-this-task) copies, so:

      - `sud_arcfactored_parser.py` exposes `Token._.parse_conf` (`head_margin`/`label_conf`/
        `alt_heads`) -- purely additive; verified byte-identical heads/labels against the packaged
        wheel's own unedited copy on 300 real Vedic dev sentences (0 mismatches / 3 285 tokens).
      - `clause_parser.py` carries `_.parse_conf` across its per-sentence Doc rebuild, exactly the
        way it already carries `_.unsandhied`/`_.translit`/`_.ltranslit` -- otherwise `parser`
        (which runs BEFORE `clause_parser` in this pipeline) would set the confidence and
        `clause_parser` would silently erase it on every call, the exact "anything that rebuilds a
        Doc owns carrying every annotation" hazard CLAUDE.md already documents for `_.unsandhied`.

    Everything else (`sa_tokenizer`, `sa_presegment`, `sud_unsandhi`, `sa_deva`,
    `sud_reported_rule`, `sud_idiom`, ...) is loaded from the packaged wheel's OWN directory,
    untouched -- `build_sud/sa/` is never written to.

    Two non-obvious things this works around, found while building this driver:
    1. `sa_sud_vedic_ufal_dcs` is separately PIP-INSTALLED in this venv (a dependency for
       `vidyut`/`indic_transliteration`), but a plain `spacy.load(path)` on the model DIRECTORY
       does not pick up that installed package's entry points at all -- the manual per-`.py`
       import dance below is still required, exactly as CLAUDE.md already found.
    2. Importing `train_arcfactored.py` (one of `sud_arcfactored_parser.py`'s own module-level
       imports) from `scripts/` drags in `import seg_code`, which eagerly registers EVERY custom
       factory this whole project defines, across every language -- colliding with the packaged
       wheel's own registrations moments later (spaCy's E004, "a factory ... already exists").
       Avoided here by putting `PKGDIR` on `sys.path` FIRST: `sud_arcfactored_parser.py`'s and
       `clause_parser.py`'s own sibling imports (`sud_cle`, `sud_joint_biaffine`,
       `train_arcfactored`) then resolve to the packaged wheel's copies, which have no
       `seg_code.py` sitting beside them, so that particular import silently no-ops.
    """
    sys.path.insert(0, str(PKGDIR))
    for name in ("sud_arcfactored_parser", "clause_parser"):
        spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    for f in PKGDIR.glob("*.py"):
        if f.stem == "__init__":
            continue
        importlib.import_module(f.stem)  # no-op for the two names forced above
    import spacy
    return spacy.load(str(MODEL_DIR))


HEADER_RE = re.compile(r"^## (\w+):\s?(.*)$")
SENT_RE = re.compile(r"^# (\w+) = (.*)$")


def parse_chapter(path):
    """Parse one DCS chapter `.conllu` file into (header dict, list of sentence dicts). A sentence
    dict has `text`/`sent_id`/`sent_counter`/`sent_subcounter` (whichever of DCS's own `# key =
    value` comment lines were present) plus `rows`, the raw tab-split CoNLL-U token/range rows in
    file order (range rows included -- needed to compute DCS's own real token count, below)."""
    header = {}
    sentences = []
    cur = None
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line:
                if cur is not None and cur["rows"]:
                    sentences.append(cur)
                cur = None
                continue
            if line.startswith("##"):
                m = HEADER_RE.match(line)
                if m:
                    header[m.group(1)] = m.group(2)
                continue
            if line.startswith("#"):
                m = SENT_RE.match(line)
                if m:
                    if cur is None:
                        cur = {"rows": []}
                    cur[m.group(1)] = m.group(2)
                continue
            if cur is not None:
                cur["rows"].append(line.split("\t"))
    if cur is not None and cur["rows"]:
        sentences.append(cur)
    return header, sentences


def dcs_token_count(rows):
    """DCS's own real token count for a sentence: every row whose ID is a plain integer, i.e.
    excluding MWT range rows (`1-2`) and empty-node rows (`1.1`, unseen in sa but excluded for
    safety)."""
    return sum(1 for r in rows if "-" not in r[0] and "." not in r[0])


def annotate_chapter(nlp, header, sentences):
    """Run every sentence's `# text` through the pipeline and render the chapter as CoNLL-U lines.
    Returns (lines, n_mismatch) where `n_mismatch` counts sentences whose pipeline token count
    disagrees with DCS's own (expected ~20% per `docs/sanskrit.md`'s CSLiser sentence-PM figures --
    recorded, never force-aligned)."""
    lines = []
    chapter = header.get("chapter", "")
    chapter_id = header.get("chapter_id", "")
    lines.append(f"# newdoc chapter = {chapter}")
    lines.append(f"# chapter_id = {chapter_id}")
    n_mismatch = 0
    for sent in sentences:
        text = sent.get("text", "")
        doc = nlp(text)
        dcs_n = dcs_token_count(sent["rows"])
        if len(doc) != dcs_n:
            n_mismatch += 1
        lines.append(f"# sent_id = {sent.get('sent_id', '')}")
        lines.append(f"# sent_counter = {sent.get('sent_counter', '')}")
        lines.append(f"# sent_subcounter = {sent.get('sent_subcounter', '')}")
        lines.append(f"# text = {text}")
        for i, t in enumerate(doc):
            head_id = 0 if t.head == t else t.head.i + 1
            lemma = t.lemma_ or "_"
            upos = t.pos_ or "_"
            feats = str(t.morph) or "_"
            deprel = t.dep_ or "_"
            misc = []
            pc = t._.parse_conf if t.has_extension("parse_conf") else None
            if pc is not None:
                misc.append(f"Conf={pc['label_conf']:.2f}")
                margin = pc["head_margin"]
                margin_s = "inf" if margin == float("inf") else f"{margin:.2f}"
                misc.append(f"Margin={margin_s}")
            row = [str(i + 1), t.text, lemma, upos, "_", feats,
                   str(head_id), deprel, "_", "|".join(misc) if misc else "_"]
            lines.append("\t".join(row))
        lines.append("")
    return lines, n_mismatch


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("glob", help="glob pattern (quote it!) matching DCS chapter .conllu files")
    ap.add_argument("--out", required=True, help="output directory for silver CoNLL-U")
    args = ap.parse_args()

    files = sorted(glob.glob(args.glob))
    if not files:
        sys.exit(f"no files matched {args.glob!r} -- check quoting/escaping (see this script's "
                  f"own docstring for the DCS filename comma-space gotcha) and verify with `ls` "
                  f"first")
    print(f"{len(files)} chapter files matched", flush=True)

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("loading sa pipeline...", flush=True)
    t_load0 = time.time()
    nlp = load_pipeline()
    print(f"pipeline loaded in {time.time() - t_load0:.1f}s: {nlp.pipe_names}", flush=True)

    total_sentences = 0
    total_mismatch = 0
    per_chapter_mismatch = collections.OrderedDict()
    t0 = time.time()
    for n, path in enumerate(files, 1):
        p = pathlib.Path(path)
        header, sentences = parse_chapter(p)
        lines, n_mismatch = annotate_chapter(nlp, header, sentences)
        (out_dir / p.name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        total_sentences += len(sentences)
        total_mismatch += n_mismatch
        per_chapter_mismatch[p.name] = (n_mismatch, len(sentences))
        if n % 10 == 0 or n == len(files):
            elapsed = time.time() - t0
            print(f"  [{n}/{len(files)}] {p.name} -- {len(sentences)} sentences, "
                  f"{n_mismatch} token-count mismatches ({elapsed:.1f}s elapsed)", flush=True)

    elapsed = time.time() - t0
    print("\n=== summary ===")
    print(f"{len(files)} chapters, {total_sentences} sentences, "
          f"{elapsed:.1f}s ({elapsed / max(total_sentences, 1) * 1000:.1f} ms/sentence)")
    pct = 100.0 * total_mismatch / max(total_sentences, 1)
    print(f"token-count mismatches vs DCS: {total_mismatch}/{total_sentences} ({pct:.1f}%)")
    print(f"output written to {out_dir}/")
    worst = sorted(per_chapter_mismatch.items(), key=lambda kv: -kv[1][0])[:5]
    print("chapters with the most mismatches:")
    for name, (n_mis, n_sent) in worst:
        print(f"  {name}: {n_mis}/{n_sent}")


if __name__ == "__main__":
    main()
