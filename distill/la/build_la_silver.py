#!/usr/bin/env python
"""Pick clean, PUNCTUATION-PROFILED Latin text for teacher pseudo-labelling and tokenise it with the RELEASED tokeniser.

Adapted from scripts/build_lzh_silver.py. Run from the repo root with `.venv/bin/python` (3.12).

    build_la_silver.py --out distill/la/silver/silver_words.spacy [--sentences 120000]
    build_la_silver.py --measure                       # leak rates per source/shingle size, no output corpus
    build_la_silver.py --selftest                      # proves every filter fires on a tiny synthetic input

SOURCES (all local, already downloaded by scripts/fetch_la_corpus.sh into assets_vec/la_corpus/):
    latin_library.tar.gz  cltk/latin_text_latin_library (plain .txt; licence NOT stated per text -- see README)
    perseus.tar.gz        PerseusDL/canonical-latinLit, ONLY the `-latN.xml` files (CC BY-SA 4.0; the -engN files are translations)
    wikisource.xml.bz2    la.wikisource (CC BY-SA 4.0 + GFDL)
    wikipedia.xml.bz2     la.wikipedia  (CC BY-SA 4.0) -- modern encyclopaedic Latin, far from the treebanks; OFF by default

WHY NOT assets_vec/la_corpus.txt / corpus_la_tokens.txt: the first is lower-cased, orthography-folded and has NO punctuation
(the vector-building fold), the second is the ITTB treebank's own text. A parser needs the punctuation.

LEAKAGE (the lzh lesson, harder here). ITTB is Aquinas, PROIEL is the Vulgate + Caesar/Cicero/Jerome/Aetheria, Perseus is
Caesar/Cicero/Sallust/Vergil/Ovid/Petronius/Tacitus -- all of it reproduced verbatim in Latin Library, Wikisource and Perseus
canonical-latinLit, in different spellings. So exclusion works on three levels:
  1. SENTENCE: no sentence may share a `--shingle`-character window of NORMALISED letters with ANY gold train/dev/test sentence.
     Normalisation (`norm_letters`): NFD, macrons/breves off, lower-case, ae/oe/æ/œ -> e, j -> i, v -> u, y -> i, h dropped,
     everything but letters dropped (so spacing, punctuation, the -que split and medieval e-for-ae spelling do not hide a leak).
  2. FILE: a source file in which more than `--file-leak-max` of sentences are caught by (1) is an EDITION OF A TREEBANK TEXT whose
     variant readings slip through (1); the whole file is dropped, not just the sentences caught.
  3. DUPLICATES: exact duplicates after normalisation are dropped.
Residual risk, stated plainly: a different recension of a treebank text with enough spelling/reading differences passes (1) and,
if it is a small file, (2). The Vulgate is the worst case (PROIEL = Weber-Gryson, Latin Library = Clementine); `--exclude-regex`
drops by path as a belt-and-braces measure and `--measure` prints per-file hit rates so you can see what (2) removed.

PUNCTUATION PROFILE (gold is BIMODAL, measured 2026-10-31 on the plain train file):
    ITTB      22 775 sents, 17.2 tok/sent, 0.071 commas/tok, every sentence ends . : ; or ?, lower-case initials
    Perseus    1 334 sents, 13.7 tok/sent, 0.067 commas/tok, ends . : ; ? !
    PROIEL    16 196 sents, 11.0 tok/sent, NO PUNCTUATION AT ALL (30 % of train tokens), 16 % capitalised initials
Raw Latin text is cut into gold-style sentences (after . ? ! ; : -- ITTB breaks at colons and semicolons too), grouped into
`--per-doc` = 10 contiguous sentences from one file (the `convert -n 10` layout) and a window is kept only if its words-per-sentence,
commas-per-word and strong-marks-per-sentence lie within the 2nd..98th percentile of the PUNCTUATED gold windows (measured at run time
from the ITTB+Perseus plain train files, or taken from the `--profile` JSON). A fraction `--strip-frac` (default 0.3, PROIEL's token share)
of the kept windows is emitted PUNCTUATION-FREE (all punctuation tokens removed), after checking words-per-sentence against the PROIEL
window range; the source sentence boundaries of those windows are stored in SENT_START so the labeller can impose them
(`teacher_label_la.py --respect-source-breaks stripped`): a teacher cannot see a boundary in text that has none, and this is the PROIEL regime.

Also dropped: characters outside Latin letters and ` , . ; : ? ! ( ) - ' "`, digits, Greek/other scripts, sentences outside
`--min-words`..`--max-words`, sentences failing the Latin-ness gate (no common function word), editorial matter.
Orthography is brought to the treebank's: macrons/breves off, j -> i, ae/oe ligatures expanded; u/v is LEFT (the student's augmenter
renders both, and PROIEL itself uses v).
"""
import argparse
import bz2
import collections
import json
import pathlib
import random
import re
import sys
import tarfile
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

FINAL = set(".?!;:")
SENT_CUT = re.compile(r"(?<=[.?!;:])\s+")
ABBREV = re.compile(r"(?:^|\s)(?:[A-Z]|Ti|Tib|Cn|Sex|Ser|Mam|Ap|Kal|Non|Id|Imp|Cos|Cons|Ann|Prid|Pl|Fil|Cic|Verg|Ov|Hor|ep|cap|lib|vers|v|sc)\.$")
ROMAN = re.compile(r"(?:^|\s)[IVXLCDM]+\.$")
ALLOWED = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌōŪūĂăĔĕĬĭŎŏŬŭÆæŒœ ,.;:?!()\-'\"“”‘’«»]+$")
LATIN_FN = {"et", "in", "non", "est", "ad", "cum", "qui", "quod", "ut", "sed", "de", "per", "ex", "autem", "esse", "enim", "quae",
            "sunt", "si", "hoc", "atque", "nec", "ab", "aut", "eius", "quam", "etiam", "iam", "sic", "tamen", "uel", "vel", "omnia",
            "erat", "se", "a", "quid", "quo", "ille", "is", "ea", "id", "te", "me", "tu", "ego", "nos", "uos", "vos"}
WIKI_JUNK = re.compile(r"__\w+__|\bcategoria:|\bfasciculus:", re.I)
PRIORITY = {"perseus": 0, "latin_library": 1, "wikisource": 2, "wikipedia": 3}


# ---------------------------------------------------------------- normalisation and shingling
def norm_letters(s):
    """The comparison key: letters only, orthography folded (see module docstring)."""
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("æ", "e").replace("œ", "e").replace("ae", "e").replace("oe", "e")
    s = s.replace("j", "i").replace("v", "u").replace("y", "i").replace("h", "")
    return "".join(c for c in s if c.isalpha())


def shingles(key, n):
    if len(key) <= n:
        return {key} if key else set()
    return {key[i:i + n] for i in range(len(key) - n + 1)}


def to_treebank_orthography(s):
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if c not in "̄̆")
    s = unicodedata.normalize("NFC", s)
    for a, b in (("æ", "ae"), ("Æ", "Ae"), ("œ", "oe"), ("Œ", "Oe"), ("j", "i"), ("J", "I")):
        s = s.replace(a, b)
    return s


# ---------------------------------------------------------------- gold side
def conllu_sentences(path):
    """Yield (forms, upos) per sentence of a plain-form CoNLL-U (multiword range lines skipped)."""
    forms, upos = [], []
    for line in open(path, encoding="utf8"):
        line = line.rstrip("\n")
        if not line:
            if forms:
                yield forms, upos
            forms, upos = [], []
        elif not line.startswith("#"):
            c = line.split("\t")
            if c[0].isdigit():
                forms.append(c[1])
                upos.append(c[3])
    if forms:
        yield forms, upos


def gold_files(gold_dir, prefix):
    d = pathlib.Path(gold_dir)
    return {sp: d / f"{prefix}-{sp}.conllu" for sp in ("train", "dev", "test")}


def gold_shingle_sets(gold_dir, prefix, n):
    out = {}
    for sp, p in gold_files(gold_dir, prefix).items():
        sh = set()
        for forms, upos in conllu_sentences(p):
            sh |= shingles(norm_letters("".join(f for f, u in zip(forms, upos) if u != "PUNCT")), n)
        out[sp] = sh
        print(f"gold {sp}: {len(sh):,} {n}-char shingles", flush=True)
    return out


def measure_profile(gold_dir, prefix, per_doc=10):
    """Window-level bounds (2nd..98th percentile) for the punctuated gold and the unpunctuated (PROIEL-like) gold."""
    p = gold_files(gold_dir, prefix)["train"]
    sents = list(conllu_sentences(p))
    punct_w, bare_w = [], []
    for i in range(0, len(sents) - per_doc + 1, per_doc):
        win = sents[i:i + per_doc]
        toks = [(f, u) for forms, upos in win for f, u in zip(forms, upos)]
        words = [f for f, u in toks if u != "PUNCT"]
        n_p = len(toks) - len(words)
        stats = dict(wps=len(words) / per_doc, comma=sum(f == "," for f, u in toks) / max(1, len(words)),
                     strong=sum(1 for forms, upos in win if upos[-1] == "PUNCT" and forms[-1] in FINAL) / per_doc)
        (punct_w if n_p > 0 else bare_w).append(stats)

    def pct(v, q):
        v = sorted(v)
        return v[int(q * (len(v) - 1))]
    prof = {}
    for name, W in (("punct", punct_w), ("bare", bare_w)):
        prof[name] = {"n_windows": len(W)}
        for k in ("wps", "comma", "strong") if name == "punct" else ("wps",):
            prof[name][k] = [round(pct([w[k] for w in W], .02), 4), round(pct([w[k] for w in W], .98), 4)]
    return prof


# ---------------------------------------------------------------- sources
def tar_files(path, keep):
    with tarfile.open(path, "r:gz") as tf:
        for m in tf:
            if m.isfile() and keep(m.name):
                fh = tf.extractfile(m)
                if fh is not None:
                    yield m.name, fh.read().decode("utf-8", errors="replace")


def wiki_pages(path):
    open_re = re.compile(r"<text[^>]*>")
    title_re = re.compile(r"<title>(.*?)</title>")
    with bz2.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        buf, inside, title = [], False, ""
        for line in fh:
            if not inside:
                m = title_re.search(line)
                if m:
                    title = m.group(1)
                m = open_re.search(line)
                if m:
                    inside, line = True, line[m.end():]
                else:
                    continue
            if "</text>" in line:
                buf.append(line[:line.index("</text>")])
                yield title, "".join(buf)
                buf, inside = [], False
            else:
                buf.append(line)



class _MarkupHelpers:
    REF = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", re.S)
    TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
    TABLE = re.compile(r"\{\|.*?\|\}", re.S)
    FILELINK = re.compile(r"\[\[(?:File|Image|Fasciculus|Imago|Categoria|Category):[^\]]*\]\]", re.I)
    PIPELINK = re.compile(r"\[\[[^\]|]*\|([^\]]*)\]\]")
    LINK = re.compile(r"\[\[([^\]]*)\]\]")
    TAG = re.compile(r"<[^>]+>")
    XMLNOTE = re.compile(r"<note[^>]*>.*?</note>|<bibl[^>]*>.*?</bibl>|<head[^>]*>.*?</head>", re.S)

    @classmethod
    def strip_wiki(cls, t):
        t = cls.REF.sub(" ", t)
        t = cls.TABLE.sub(" ", t)
        for _ in range(6):
            t, n = cls.TEMPLATE.subn(" ", t)
            if not n:
                break
        t = cls.FILELINK.sub(" ", t)
        t = cls.PIPELINK.sub(r"\1", t)
        t = cls.LINK.sub(r"\1", t)
        t = cls.TAG.sub(" ", t)
        t = t.replace("'''", " ").replace("''", " ")
        return re.sub(r"^[=*#:;|!].*$", " ", t, flags=re.M)


def iter_documents(source, root, limit_docs=0):
    """Yield (doc_name, raw_text) with markup removed but PUNCTUATION kept."""
    blc = _MarkupHelpers   # copied from scripts/build_la_corpus.py, which runs argparse at import and so cannot be imported
    n = 0
    if source == "latin_library":
        it = ((nm, t) for nm, t in tar_files(root / "latin_library.tar.gz", lambda nm: nm.endswith(".txt")))
    elif source == "perseus":
        it = ((nm, blc.TAG.sub(" ", blc.XMLNOTE.sub(" ", t))) for nm, t in
              tar_files(root / "perseus.tar.gz", lambda nm: re.search(r"-lat\d*\.xml$", nm) is not None))
    else:
        f = "wikisource.xml.bz2" if source == "wikisource" else "wikipedia.xml.bz2"
        it = ((f"{source}:{t}", blc.strip_wiki(x)) for t, x in wiki_pages(root / f))
    for nm, text in it:
        yield nm, text
        n += 1
        if limit_docs and n >= limit_docs:
            return


def cut_sentences(text):
    """Gold-style cut: after . ? ! ; : followed by whitespace, except after an abbreviation or a Roman numeral.
    Paragraph breaks always end a sentence (a heading has no mark and must not glue to the next paragraph)."""
    for para in re.split(r"\n\s*\n|\n(?=\S)", text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        buf = ""
        for piece in SENT_CUT.split(para):
            buf = (buf + " " + piece).strip() if buf else piece
            if buf and buf[-1] in FINAL and not (buf[-1] == "." and (ABBREV.search(buf) or ROMAN.search(buf))):
                yield buf
                buf = ""
        if buf:   # unterminated tail: a heading or a fragment; the caller's filters decide
            yield buf


# ---------------------------------------------------------------- sentence filters
def sentence_ok(s, st, min_words, max_words):
    """Cheap content filters. Counts in `st`; returns True if the sentence survives."""
    if re.search(r"\d", s):
        st["digits"] += 1
        return False
    if not ALLOWED.match(s) or WIKI_JUNK.search(s):
        st["charset"] += 1
        return False
    words = re.findall(r"[^\W\d_]+", s)
    if not min_words <= len(words) <= max_words:
        st["length"] += 1
        return False
    if not (LATIN_FN & {w.lower() for w in words}):
        st["not_latin"] += 1
        return False
    if s[-1] not in FINAL:
        st["no_final_mark"] += 1
        return False
    return True


def collect(sources, root, gold_sh, a, st):
    """Per-source, per-file lists of CLEAN sentences. `gold_sh` = union of the gold shingle sets."""
    seen = set()
    files = []   # (source, name, [sentences])
    file_stats = []
    for src in sources:
        n_sent = 0
        for name, text in iter_documents(src, root, a.limit_docs):
            if a.exclude_regex and re.search(a.exclude_regex, name):
                st["excluded_path"] += 1
                continue
            cand, leaked, total = [], 0, 0
            for s in cut_sentences(text):
                st["sentences"] += 1
                if not sentence_ok(s, st, a.min_words, a.max_words):
                    continue
                total += 1
                key = norm_letters(s)
                if shingles(key, a.shingle) & gold_sh:
                    leaked += 1
                    st["gold_shingle"] += 1
                    continue
                cand.append((s, key))
            n_sent += total
            if total >= 20 and leaked / total > a.file_leak_max:
                st["file_dropped"] += 1
                st["file_dropped_sents"] += len(cand)
                file_stats.append((src, name, total, leaked, True))
                continue
            kept = []
            for s, key in cand:
                if key in seen:
                    st["dup"] += 1
                else:
                    seen.add(key)
                    kept.append(to_treebank_orthography(s))
            if kept:
                files.append((src, name, kept))
            if total >= 20:
                file_stats.append((src, name, total, leaked, False))
            if a.cap_per_source and n_sent >= a.cap_per_source:
                break
    return files, file_stats


# ---------------------------------------------------------------- windows
def window_stats(win):
    words = [w for s in win for w in re.findall(r"[^\W\d_]+", s)]
    return dict(wps=len(words) / len(win), comma=sum(s.count(",") for s in win) / max(1, len(words)),
                strong=sum(1 for s in win if s[-1] in FINAL) / len(win))


def in_range(v, lohi):
    return lohi[0] <= v <= lohi[1]


def make_windows(files, prof, per_doc, st):
    punct, bare = [], []
    for src, name, sents in files:
        for i in range(0, len(sents) - per_doc + 1, per_doc):
            win = sents[i:i + per_doc]
            w = window_stats(win)
            ok_p = all(in_range(w[k], prof["punct"][k]) for k in ("wps", "comma", "strong"))
            ok_b = in_range(w["wps"], prof["bare"]["wps"])
            if ok_p:
                punct.append((src, win))
                if ok_b:
                    bare.append((src, win))   # eligible to be emitted punctuation-free as well
            else:
                st["window_profile"] += 1
    return punct, bare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--root", default="assets_vec/la_corpus")
    ap.add_argument("--gold-dir", default="assets_la", help="plain-form CoNLL-U of the three treebanks (read only)")
    ap.add_argument("--prefix", default="la_ittbproiel-sud")
    ap.add_argument("--gold-suffix", default="", help="'' for la_ittbproiel-sud-train.conllu; plain forms are what we compare on")
    ap.add_argument("--sources", default="perseus,latin_library,wikisource")
    ap.add_argument("--sentences", type=int, default=120000)
    ap.add_argument("--shingle", type=int, default=24, help="normalised-letter window; ~4 words")
    ap.add_argument("--file-leak-max", type=float, default=0.02)
    ap.add_argument("--exclude-regex", default="", help="drop documents whose path/title matches (belt and braces)")
    ap.add_argument("--min-words", type=int, default=4)
    ap.add_argument("--max-words", type=int, default=50)
    ap.add_argument("--per-doc", type=int, default=10)
    ap.add_argument("--strip-frac", type=float, default=0.3)
    ap.add_argument("--profile", help="JSON from a previous run; default: measured from the gold now")
    ap.add_argument("--cap-per-source", type=int, default=600000, help="sentences examined per source (0 = all)")
    ap.add_argument("--limit-docs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seg", default="released", help="'released' builds the sud.LatinEncliticTokenizer.v1 pipeline from scripts/la_tokenizer.py")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a)

    root = ROOT / a.root
    prof = json.load(open(a.profile)) if a.profile else measure_profile(a.gold_dir, a.prefix, a.per_doc)
    print("gold window profile:", json.dumps(prof), flush=True)
    sources = [s for s in a.sources.split(",") if s]

    if a.measure:
        return measure(a, root, sources)
    if not a.out:
        ap.error("--out required")

    sets = gold_shingle_sets(a.gold_dir, a.prefix, a.shingle)
    gold_sh = set().union(*sets.values())
    st = collections.Counter()
    files, file_stats = collect(sources, root, gold_sh, a, st)
    punct, bare = make_windows(files, prof, a.per_doc, st)
    print("sentence filter:", dict(st), f"| windows punct-ok {len(punct)} bare-eligible {len(bare)}", flush=True)

    rng = random.Random(a.seed)
    n_docs = a.sentences // a.per_doc
    rng.shuffle(punct)
    chosen_p = punct[:n_docs]
    chosen_ids = {id(w) for _s, w in chosen_p}
    n_strip = int(len(chosen_p) * a.strip_frac)
    # stripped windows come from the bare-eligible ones among the chosen (so the quota never starves the pool)
    elig = [i for i, (_s, w) in enumerate(chosen_p) if any(w is b for _t, b in bare)]
    rng.shuffle(elig)
    strip_idx = set(elig[:n_strip])
    print(f"docs {len(chosen_p)} (~{len(chosen_p) * a.per_doc} sentences); stripped {len(strip_idx)} of requested {n_strip}", flush=True)

    import spacy
    from spacy.tokens import Doc, DocBin
    from la_tokenizer import make_la_enclitic_tokenizer
    nlp = spacy.blank("la")
    nlp.tokenizer = make_la_enclitic_tokenizer()(nlp)

    db, n_tok, by_src = DocBin(attrs=["ORTH", "SPACY", "SENT_START"]), 0, collections.Counter()
    for di, (src, win) in enumerate(chosen_p):
        words, spaces, starts = build_doc_arrays(nlp, win, di in strip_idx)
        if post_tokenisation_leak(words, starts, gold_sh, a.shingle):   # last line of defence: re-check on the TOKENS the student will see
            st["post_token_leak_docs"] += 1
            continue
        doc = Doc(nlp.vocab, words=words, spaces=spaces, sent_starts=starts)
        db.add(doc)
        n_tok += len(words)
        by_src[src] += 1
    print("post-tokenisation leak re-check dropped", st["post_token_leak_docs"], "docs", flush=True)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    db.to_disk(out)
    json.dump({"profile": prof, "args": vars(a), "filter": dict(st), "docs_by_source": dict(by_src), "tokens": n_tok,
               "stripped_docs": len(strip_idx), "file_leaks": [list(x) for x in file_stats if x[4]]},
              open(out.with_suffix(".json"), "w"), indent=1)
    print(f"wrote {out}: {len(db)} docs, {n_tok} tokens; by source {dict(by_src)}", flush=True)


def post_tokenisation_leak(words, starts, gold_sh, n):
    idx = [i for i, f in enumerate(starts) if f] + [len(words)]
    for a_, b_ in zip(idx, idx[1:]):
        if shingles(norm_letters("".join(words[a_:b_])), n) & gold_sh:
            return True
    return False


def build_doc_arrays(nlp, win, strip):
    words, spaces, starts = [], [], []
    for s in win:
        first = True
        for t in nlp.tokenizer(s):
            if strip and (t.is_punct or not any(c.isalpha() for c in t.text)):
                continue
            words.append(t.text)
            spaces.append(bool(t.whitespace_))
            starts.append(first)
            first = False
        if spaces:
            spaces[-1] = True
    return words, spaces, starts


def measure(a, root, sources):
    """Leak rate of each local source against the three treebanks, for several shingle sizes. No corpus is written."""
    rows = []
    sizes = (16, 24, 40)
    setsby = {n: gold_shingle_sets(a.gold_dir, a.prefix, n) for n in sizes}
    for src in sources:
        tot, hit = 0, {n: collections.Counter() for n in sizes}
        files = collections.defaultdict(lambda: [0, 0])
        for name, text in iter_documents(src, root, a.limit_docs):
            for s in cut_sentences(text):
                st = collections.Counter()
                if not sentence_ok(s, st, a.min_words, a.max_words):
                    continue
                tot += 1
                key = norm_letters(s)
                files[name][0] += 1
                for n in sizes:
                    sh = shingles(key, n)
                    h = [sp for sp in ("train", "dev", "test") if sh & setsby[n][sp]]
                    for sp in h:
                        hit[n][sp] += 1
                    if h:
                        hit[n]["any"] += 1
                        if n == a.shingle:
                            files[name][1] += 1
            if a.cap_per_source and tot >= a.cap_per_source:
                break
        print(f"\n== {src}: {tot:,} candidate sentences (digits/charset/length/Latin-ness filtered)")
        for n in sizes:
            print(f"   shingle {n:2d}: any {100 * hit[n]['any'] / max(1, tot):5.2f} %   train {100 * hit[n]['train'] / max(1, tot):5.2f} "
                  f"dev {100 * hit[n]['dev'] / max(1, tot):5.2f} test {100 * hit[n]['test'] / max(1, tot):5.2f}")
        big = sorted(((v[1] / v[0], k, v[0]) for k, v in files.items() if v[0] >= 20), reverse=True)[:8]
        nfiles = sum(1 for v in files.values() if v[0] >= 20)
        dropped = sum(1 for v in files.values() if v[0] >= 20 and v[1] / v[0] > a.file_leak_max)
        print(f"   files with >=20 sentences: {nfiles}; would be dropped at --file-leak-max {a.file_leak_max}: {dropped}")
        for r, k, n in big:
            print(f"      {100 * r:5.1f} %  of {n:5d}  {k[:70]}")
        rows.append((src, tot))


def selftest(a):
    """Every filter, fired on a synthetic input built from REAL gold sentences re-spelt the way an edition would."""
    gold = list(conllu_sentences(ROOT / a.gold_dir / f"{a.prefix}-train.conllu"))
    long = [(f, u) for f, u in gold if len(f) >= 12][:3]
    real = [" ".join(f for f, u2 in zip(*x) if u2 != "PUNCT") + "." for x in long]
    respelt = (real[0].replace("u", "v", 3).replace("i", "j", 2).replace("ae", "æ").capitalize())   # edition spelling of a TEST/TRAIN sentence
    fresh = "Cras in horto viridi puer parvus librum legit, sed pater aliquid dicere non vult."   # invented: in no treebank
    lines = [respelt, real[1], fresh, fresh, "Hoc est 12 liber primus.", "The quick brown fox jumps over the dog.",
             "Et.", "Ὁ λόγος ἦν πρὸς τὸν θεόν et in principio erat.", "sed non est quod dicam nunc sine fine"]
    text = "\n\n".join(lines)
    sets = gold_shingle_sets(a.gold_dir, a.prefix, a.shingle)
    gold_sh = set().union(*sets.values())
    st, seen, kept = collections.Counter(), set(), []
    for s in cut_sentences(text):
        st["sentences"] += 1
        if not sentence_ok(s, st, a.min_words, a.max_words):
            continue
        key = norm_letters(s)
        if shingles(key, a.shingle) & gold_sh:
            st["gold_shingle"] += 1
        elif key in seen:
            st["dup"] += 1
        else:
            seen.add(key)
            kept.append(s)
    print("selftest counters:", dict(st))
    print("kept:", kept)
    assert st["gold_shingle"] == 2, "re-spelt gold sentence and the verbatim one must both be caught"
    assert st["dup"] == 1 and st["digits"] == 1 and st["not_latin"] == 1 and st["charset"] == 1
    assert st["length"] >= 1 and st["no_final_mark"] == 1
    assert len(kept) == 1 and kept[0].startswith("Cras")
    # windows / profile
    prof = measure_profile(a.gold_dir, a.prefix)
    print("profile:", json.dumps(prof))
    bad = ["Ecce."] * 10
    assert not in_range(window_stats(bad)["wps"], prof["punct"]["wps"])
    print("SELFTEST OK: gold leak (verbatim + re-spelt), duplicate, digits, charset/Greek/English, length, Latin-ness, "
          "missing final mark, window profile all fire")


if __name__ == "__main__":
    main()
