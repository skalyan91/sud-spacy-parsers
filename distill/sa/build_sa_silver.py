#!/usr/bin/env python
"""Pick clean, unannotated Sanskrit sentences for teacher pseudo-labelling (adapted from
scripts/build_lzh_silver.py; read that docstring first, then this one for what differs).

    build_sa_silver.py measure                       # leak table + gold profile, writes nothing but a JSON
    build_sa_silver.py build --out silver_sa [--sentences 60000] [--tokenise]
    build_sa_silver.py selftest                      # proves each filter fires (no DCS, no model needed)

SOURCE. DCS (Hellwig, CC BY 4.0), `assets_dcs/dcs/data/conllu/files/**/*.conllu`: 15 900 chapter files,
~244 k sentences, 1.7 M tokens, NO dependency annotation. Only `# text` (DCS's own editorial SANDHIED
surface) goes into the silver; the DCS lemmas/morphology/Unsandhied are used for the EXCLUSION keys and are
never copied into the output, because the student reads the released pipeline's own PREDICTED
tok2vec/tagger/morphologizer/lemmatizer (scripts/train_arcfactored.py, `annotate_upstream`).

WHY THIS IS HARDER THAN lzh. The Vedic SUD treebank IS DCS text: its tokens carry DCS `OccId`s, so the
leak is not a coincidence of quotation but the same corpus. Three exclusion layers, strongest first:

  1. OccId JOIN (exact, token-level). A DCS sentence containing ANY OccId that occurs in the gold
     train/dev/test conllus is dropped. Ground truth for layers 2-3 (it is how their recall is measured).
  2. TEXT SHINGLES on the SANDHIED surface AND on the UNSANDHIED (padapaṭha) form AND on the joined FORM
     column. Surface alone misses a sentence whose sandhi or hyphenation differs between editions;
     unsandhied alone misses UFAL-style prose with no Unsandhied column (UFAL has neither OccId nor
     Unsandhied, so layer 1 cannot see it at all and layer 2 is the only protection for the UFAL test).
  3. Exact-duplicate removal on the letters-only unsandhied key (formulaic lines recur: `tathā`, mantras
     repeated across Saṃhitās).

SHINGLE LENGTH. Letters only (diacritics kept, spaces, hyphens, avagraha, danda, digits dropped), so the
unit is a letter, not a word. Sanskrit words average ~7 letters (compounds), against lzh's one character per
morpheme, so lzh's 10 is ~1.5 words here and would delete every formulaic phrase. Default 16 (~2-3 words; `measure` shows 24 misses 41/2 702 OccId-matched test sentences on text alone, 16 misses 16):
long enough that a shared quotation or parallel verse-line must be near-verbatim, short enough that a
re-sandhied copy of a test line still shares a window with it. `measure` prints the cost curve
(share of non-OccId sentences dropped) for several lengths so the default is a reading of data, not a
guess. A key shorter than the shingle is compared WHOLE.

PROFILE FILTER (the lzh lesson: filter silver to the GOLD profile or the teacher teaches a different
task). Measured from the gold train conllu, `measure` prints it:
  * words per unit: gold are CLAUSE units (`sent_id` 70340_1, _2 ...), mean ~7.5 tokens; DCS sentences are
    verse lines / clauses of similar size. Window = gold [p1, p99] words by default.
  * script: letters must be in the IAST inventory the gold uses (no Devanagari, Latin-only words, digits,
    brackets, ideographs). DCS `# text` carries no danda; neither does the gold (0 PUNCT arcs in
    corpus_sa_mwt_rl2), so there is no pause-mark profile to match.
  * per-text cap (`--max-share-per-text`): DCS is dominated by a few huge works, so without a cap the
    silver would be the epics and the Purāṇas only.

TOKENISER. `--tokenise` runs each sentence through the RELEASED `sa.SanskritInputTokenizer.v3` (CSLiser ->
de-CSLiser -> de-sandhi), one sentence per call, exactly as scripts/annotate_dcs_epic.py does. Load it
STANDALONE (no repo on sys.path, any cwd):

    import spacy
    nlp = spacy.load("sa_sud_vedic_ufal_dcs")      # the installed 0.4.2 wheel; runs from /tmp
    doc = nlp.tokenizer(text)                      # tokens + Compound=Yes in MORPH; heads unset
    # Running the FULL pipeline additionally needs `pip install vidyut` and
    #   VIDYUT_DATA=<dir>/vidyut-data/kosha          (the morphology analyser channel; without it
    #   sud_analyser_embed.py raises, by design: it refuses to parse worse silently)

Docs are saved with ORTH/SPACY/MORPH only, one sentence per doc (train_arcfactored.py `--presegment` explodes
by `doc.sents`; a labelled single-root tree gives exactly one).
"""
import argparse
import collections
import glob
import json
import pathlib
import random
import sys
import unicodedata

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
# conllu_misc is the daṇḍa-safe MISC reader (never split("|") by hand). It is loaded BY PATH, not by putting
# scripts/ on sys.path: with scripts/ importable, spacy.load of the installed wheel finds the repo copies of
# sud_arcfactored_parser & co. first and dies with E004 "a factory ... already exists" (hazard 4 territory).
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("conllu_misc_by_path", REPO / "scripts" / "conllu_misc.py")
_cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cm)
misc_get = _cm.misc_get

DCS_GLOB = "assets_dcs/dcs/data/conllu/files/**/*.conllu"
GOLD_FILES = [
    # exactly the sa arm's training/dev/test conllus, plus the full UFAL and Vedic treebanks (every split,
    # every representation that exists) so that a sentence held out of THIS arm's split is still excluded.
    "corpus_sa_mwt_rl2/train.csl_mwt.conllu",
    "corpus_sa_mwt_rl2/sa_vedic-sud-dev.relabeled_ext.csl_mwt.conllu",
    "corpus_sa_mwt_rl2/sa_vedic-sud-test.relabeled_ext.csl_mwt.conllu",
    "assets_sa_ufal/SUD_Sanskrit-UFAL/sa_ufal-sud-test.conllu",          # ALL 230 UFAL sentences
    "assets_sa_ufal/SUD_Sanskrit-UFAL/sa_ufal_train.csl_mwt.conllu",
    "assets_sa_ufal/SUD_Sanskrit-UFAL/sa_ufal_test.csl_mwt.conllu",
    "assets_sa/SUD_Sanskrit-Vedic/sa_vedic-sud-dev.conllu",
    "assets_sa/SUD_Sanskrit-Vedic/sa_vedic-sud-test.conllu",
]
# which split each gold file belongs to, for the per-split leak table
SPLIT_OF = {"train": "train", "dev": "dev", "test": "test"}

_FOLD = str.maketrans({"ṁ": "ṃ", "’": "", "'": "", "ऽ": ""})


def letters(s):
    """Letters-only key: NFC, lower-case, ṁ->ṃ, drop everything that is not a letter or a combining mark."""
    s = unicodedata.normalize("NFC", s).lower().translate(_FOLD)
    return "".join(c for c in s if unicodedata.category(c)[0] in "LM")


def shingles(k, n):
    if len(k) <= n:
        return {k} if k else set()
    return {k[i:i + n] for i in range(len(k) - n + 1)}


def iter_conllu_sentences(path):
    """Yield dict(sent_id, text, text_ortho, forms, unsandhied, occ) per sentence of one conllu."""
    cur = None

    def flush(c):
        return c if c and c["forms"] else None

    for raw in open(path, encoding="utf8"):
        line = raw.rstrip("\n")
        if not line:
            c = flush(cur)
            if c:
                yield c
            cur = None
            continue
        if cur is None:
            cur = dict(sent_id="", text="", text_ortho="", forms=[], unsandhied=[], occ=[], cmp=[])
        if line.startswith("#"):
            if line.startswith("# sent_id"):
                cur["sent_id"] = line.split("=", 1)[1].strip()
            elif line.startswith("# text_ortho"):
                cur["text_ortho"] = line.split("=", 1)[1].strip()
            elif line.startswith("# text "):
                cur["text"] = line.split("=", 1)[1].strip()
            continue
        f = line.split("\t")
        if len(f) < 10 or "-" in f[0] or "." in f[0]:
            continue
        cur["forms"].append(f[1])
        # DCS marks a non-final compound member `Case=Cpd`; the gold csl_mwt corpora call the same thing
        # `Compound=Yes`. Approximate (the gold rule also uses hyphen joins); the released-tokeniser path
        # gets the exact feature from the tokeniser instead, which is why it stays the default.
        cur["cmp"].append(int(bool({"Case=Cpd", "Compound=Yes"} & set(f[5].split("|")))))
        u = misc_get(f[9], "Unsandhied")
        cur["unsandhied"].append(u if u else f[1])
        o = misc_get(f[9], "OccId")
        if o:
            cur["occ"].append(o)
    c = flush(cur)
    if c:
        yield c


def sentence_keys(s):
    """The three comparison keys of a sentence (surface / joined forms / unsandhied)."""
    surf = letters(s["text_ortho"] or s["text"])
    return {"surf": surf, "form": letters("".join(s["forms"])), "unsa": letters("".join(s["unsandhied"]))}


class Gold:
    """Everything the silver must not resemble. Built once from the gold conllus."""

    def __init__(self, files, ns):
        self.ns = ns
        self.occ = {}                                   # OccId -> split
        self.sh = {n: set() for n in ns}                # shingle hashes over surf+form+unsa of ALL gold
        self.exact = set()                              # whole keys (short sentences)
        self.n_sent = collections.Counter()
        self.words = []                                 # profile, train only
        self.alphabet = collections.Counter()
        for f in files:
            p = pathlib.Path(f)
            if not p.exists():
                print(f"  gold file missing, skipped: {f}", file=sys.stderr)
                continue
            split = "train" if "train" in p.name else "dev" if "dev" in p.name else "test"
            for s in iter_conllu_sentences(p):
                self.n_sent[split] += 1
                for o in s["occ"]:
                    self.occ.setdefault(o, split)
                for k in sentence_keys(s).values():
                    if not k:
                        continue
                    self.exact.add(hash(k))
                    for n in ns:
                        self.sh[n].update(hash(x) for x in shingles(k, n))
                if split == "train" and p.name.startswith("train.csl_mwt.conllu"):
                    w = (s["text_ortho"] or s["text"]).split()
                    self.words.append(len(w))
                    self.alphabet.update(unicodedata.normalize("NFC", (s["text_ortho"] or s["text"]).lower()))

    def hit(self, s, n):
        """Which layer drops this sentence ('' = clean)."""
        if any(o in self.occ for o in s["occ"]):
            return "occid"
        for name, k in sentence_keys(s).items():
            if k and hash(k) in self.exact:
                return "exact:" + name
            if k and any(hash(x) in self.sh[n] for x in shingles(k, n)):
                return "shingle:" + name
        return ""

    def profile(self):
        w = sorted(self.words)
        q = lambda p: w[min(len(w) - 1, int(p * len(w)))]
        inv = {c for c, v in self.alphabet.items()
               if v >= 20 and (unicodedata.category(c)[0] in "LM" or c in " -'")}   # >=20 drops stray glyphs (one U+FF71 sits in train)
        return {"units": len(w), "words_mean": sum(w) / len(w), "p01": q(.01), "p05": q(.05), "p50": q(.5),
                "p95": q(.95), "p99": q(.99), "alphabet": "".join(sorted(inv))}


def good_script(text, alphabet):
    t = unicodedata.normalize("NFC", text.lower())
    return bool(t.strip()) and all(c in alphabet or c.isspace() for c in t)


def iter_dcs(pattern):
    for f in sorted(glob.glob(pattern, recursive=True)):
        p = pathlib.Path(f)
        for s in iter_conllu_sentences(p):
            s["work"] = p.parent.name
            s["file"] = p.name
            yield s


def measure(a):
    ns = sorted(set(a.shingles))
    g = Gold(GOLD_FILES, ns)
    prof = g.profile()
    print("gold sentences per split:", dict(g.n_sent), "| gold OccIds:", len(g.occ))
    print("gold profile (train.csl_mwt):", {k: v for k, v in prof.items() if k != "alphabet"})
    tot = 0
    by_occ = collections.Counter()
    miss = {n: collections.Counter() for n in ns}      # ID-matched sentences the shingle layer FAILS to catch
    extra = {n: 0 for n in ns}                         # non-ID sentences the shingle layer drops
    layer = {n: collections.Counter() for n in ns}
    nodanda = 0
    texts = collections.Counter()
    for s in iter_dcs(a.dcs):
        tot += 1
        texts[s["work"]] += 1
        nodanda += not any(c in s["text"] for c in "|।॥")
        splits = {g.occ[o] for o in s["occ"] if o in g.occ}
        if splits:
            by_occ["any"] += 1
            for sp in splits:
                by_occ[sp] += 1
        for n in ns:
            h = g.hit(s, n)
            layer[n][h.split(":")[0] or "clean"] += 1
            if splits and h == "occid":
                # would layers 2-3 alone have caught it? re-test with the OccId layer masked
                saved = s["occ"]; s["occ"] = []
                if not g.hit(s, n):
                    miss[n][next(iter(splits))] += 1
                s["occ"] = saved
            elif not splits and h:
                extra[n] += 1
    non_id = tot - by_occ["any"]
    res = {"dcs_sentences": tot, "occid_overlap": dict(by_occ),
           "share_with_danda_in_text": 1 - nodanda / tot,
           "per_shingle": {n: {"layers": dict(layer[n]), "occid_missed_by_text_layers": dict(miss[n]),
                               "non_occid_dropped": extra[n], "non_occid_dropped_share": extra[n] / non_id}
                           for n in ns},
           "profile": prof, "top_works": texts.most_common(12)}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    pathlib.Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1))


def build(a):
    g = Gold(GOLD_FILES, [a.shingle])
    prof = g.profile()
    lo = a.min_words or prof["p01"]
    hi = a.max_words or prof["p99"]
    print(f"gold profile: {prof['units']} units, words/unit mean {prof['words_mean']:.2f}, keep [{lo}, {hi}]", flush=True)
    st = collections.Counter()
    seen = set()
    by_work = collections.defaultdict(list)
    for s in iter_dcs(a.dcs):
        st["total"] += 1
        nw = len(s["text"].split())
        if not s["text"].strip():
            st["empty"] += 1
        elif not good_script(s["text"], prof["alphabet"]):
            st["script"] += 1
        elif not lo <= nw <= hi:
            st["length"] += 1
        else:
            h = g.hit(s, a.shingle)
            if h:
                st["gold:" + h.split(":")[0]] += 1
                continue
            k = letters("".join(s["unsandhied"]))
            if k in seen:
                st["dup"] += 1
                continue
            seen.add(k)
            by_work[s["work"]].append({"id": s["sent_id"], "file": s["file"], "work": s["work"],
                                       "text": s["text"], "unsandhied": " ".join(s["unsandhied"]), "words": nw,
                                       "tok": s["forms"], "cmp": s["cmp"]})
    rng = random.Random(a.seed)
    cap = max(1, int(a.sentences * a.max_share_per_text))
    chosen = []
    for w, rows in by_work.items():
        rng.shuffle(rows)
        chosen += rows[:cap]
    rng.shuffle(chosen)
    chosen = chosen[:a.sentences]
    st["kept_before_cap"] = sum(map(len, by_work.values()))
    st["written"] = len(chosen)
    print("filter:", dict(st), flush=True)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "silver_sentences.jsonl", "w", encoding="utf8") as f:
        for r in chosen:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    comp = collections.Counter(r["work"] for r in chosen)
    (out / "silver_report.json").write_text(json.dumps(
        {"filter": dict(st), "shingle": a.shingle, "words_window": [lo, hi], "gold_profile": {k: v for k, v in prof.items() if k != "alphabet"},
         "works": comp.most_common()}, ensure_ascii=False, indent=1))
    print("works in output:", comp.most_common(8))
    if a.tokenise:
        from spacy.tokens import Doc, DocBin
        if a.tokens == "released":
            import spacy
            nlp = spacy.load(a.model)       # full wheel; only the tokenizer is called
            vocab = nlp.vocab
        else:
            import spacy
            vocab = spacy.blank("xx").vocab
        db, n_tok = DocBin(attrs=["ORTH", "SPACY", "MORPH"]), 0
        for i, r in enumerate(chosen):
            if a.tokens == "released":
                d0 = nlp.tokenizer(r["text"])
                words, spaces, morphs = [t.text for t in d0], [bool(t.whitespace_) for t in d0], [str(t.morph) for t in d0]
            else:   # DCS's own padapaṭha tokens (MWT members unsandhied, standalone tokens sandhied: the csl_mwt convention)
                words, spaces, morphs = r["tok"], [True] * len(r["tok"]), ["Compound=Yes" if c else "" for c in r["cmp"]]
            d = Doc(vocab, words=words, spaces=spaces)
            for t, m in zip(d, morphs):
                if m:                        # ⚠ UNSET != EMPTY MORPH (CLAUDE.md, cost sa 6.8 LAS): never write ""
                    t.set_morph(m)
            db.add(d)
            n_tok += len(d)
            if i % 5000 == 0:
                print(f"  tokenised {i}/{len(chosen)}", flush=True)
        db.to_disk(out / "silver_words.spacy")
        print(f"wrote {out/'silver_words.spacy'} ({a.tokens} tokens): {len(chosen)} docs, {n_tok} tokens")


def selftest(_):
    """Every filter must fire on a planted case, and a novel line must survive."""
    import tempfile
    tmp = pathlib.Path(tempfile.mkdtemp())
    gold = tmp / "train.csl_mwt.conllu"
    row = "{i}\t{f}\t{l}\tNOUN\t_\t_\t0\troot\t_\tOccId={o}|Unsandhied={u}\n"
    gold.write_text(
        "# sent_id = g1\n# text = tapaḥ-svādhyāya-niratam tapasvī vāgvidāṃ varam\n"
        "# text_ortho = tapaḥsvādhyāyanirataṃ tapasvī vāgvidāṃ varam\n"
        + "".join(row.format(i=i + 1, f=f, l="x", o=111 + i, u=u) for i, (f, u) in enumerate(zip(
            "tapaḥsvādhyāyanirataṃ tapasvī vāgvidāṃ varam".split(), "tapaḥsvādhyāyaniratam tapasvī vāgvidām varam".split()))) + "\n"
        "# sent_id = g2\n# text = ko 'nasūyakaḥ saṃjñāyāḥ prabhavati nityam\n# text_ortho = ko 'nasūyakaḥ saṃjñāyāḥ prabhavati nityam\n"
        + row.format(i=1, f="kaḥ", l="kim", o=222, u="kaḥ") + "\n")
    g = Gold([str(gold)], [16])
    def mk(text, unsa=None, occ=()):
        return {"sent_id": "x", "text": text, "text_ortho": "", "forms": text.split(), "occ": list(occ),
                "unsandhied": (unsa or text).split()}
    cases = [
        ("exact surface copy", mk("tapaḥsvādhyāyanirataṃ tapasvī vāgvidāṃ varam"), True),
        ("re-spaced / ṁ / hyphenated copy", mk("tapaḥ-svādhyāya-nirataṁ tapasvī vāg-vidāṁ varam"), True),
        ("different sandhi, same padapāṭha (unsandhied layer)", mk("tapaḥsvādhyāyanirataṃ tapasvī vāgvidāṃ varam".replace("ṃ", "m"), "tapaḥsvādhyāyaniratam tapasvī vāgvidām varam"), True),
        ("OccId only (text rewritten)", mk("nāradaṃ paripapraccha vālmīkir munipuṃgavam", occ=["222"]), True),
        ("avagraha dropped", mk("ko nasūyakaḥ saṃjñāyāḥ prabhavati nityam"), True),
        ("long shared quotation inside a new sentence", mk("atha uktam tapaḥsvādhyāyanirataṃ tapasvī vāgvidāṃ iti"), True),
        ("novel sentence", mk("nāradaṃ paripapraccha vālmīkir munipuṃgavam"), False),
        ("short formulaic overlap (< shingle) is NOT dropped", mk("tapasvī varam"), False),
    ]
    bad = 0
    for name, s, want in cases:
        h = g.hit(s, 16)
        ok = bool(h) == want
        bad += not ok
        print(f"  {'ok ' if ok else 'BAD'}  {name:55s} -> {h or 'clean'}")
    # script and length filters
    prof_alpha = "abcdefghijklmnopqrstuvwxyzāīūṛṝḷṅñṭḍṇśṣḥṃ' -"
    for name, text, want in [("devanagari", "तपः स्वाध्याय", False), ("digits", "tapas 12", False), ("iast", "tapas svādhyāya", True)]:
        ok = good_script(text, prof_alpha) == want
        bad += not ok
        print(f"  {'ok ' if ok else 'BAD'}  script filter: {name}")
    print("SELFTEST", "FAILED" if bad else "PASSED")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["measure", "build", "selftest"])
    ap.add_argument("--dcs", default=str(REPO / DCS_GLOB))
    ap.add_argument("--shingles", type=int, nargs="+", default=[12, 16, 24, 32], help="measure: lengths to cost")
    ap.add_argument("--shingle", type=int, default=16)
    ap.add_argument("--json", default=str(HERE / "silver_leak_measurement.json"))
    ap.add_argument("--out", default=str(HERE / "silver_sa"))
    ap.add_argument("--sentences", type=int, default=60000)
    ap.add_argument("--min-words", type=int, default=0)
    ap.add_argument("--max-words", type=int, default=0)
    ap.add_argument("--max-share-per-text", type=float, default=0.10)
    ap.add_argument("--tokenise", action="store_true")
    ap.add_argument("--tokens", choices=["released", "dcs"], default="released",
                    help="released = the shipped raw-text tokeniser (the lzh protocol, matches deployment); "
                         "dcs = DCS's own gold tokens (no tokeniser noise; matches the gold-token score)")
    ap.add_argument("--model", default="sa_sud_vedic_ufal_dcs")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd != "selftest":
        import os
        os.chdir(REPO)
    {"measure": measure, "build": build, "selftest": selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
