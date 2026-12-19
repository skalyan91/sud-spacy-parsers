#!/usr/bin/env python
"""Pick clean, gold-profiled English web text for teacher pseudo-labelling and tokenise it with the RELEASED tokeniser.

    .venv/bin/python distill/en/build_en_silver.py --measure-splitter
    .venv/bin/python distill/en/build_en_silver.py --measure-leak [--max-docs 20000]
    .venv/bin/python distill/en/build_en_silver.py --selftest
    .venv/bin/python distill/en/build_en_silver.py --out distill/en/silver/silver_words.spacy \
        [--c4 PATH.json.gz ...] [--text FILE ...] [--sentences 150000] [--shingle 8]

Adapted from scripts/build_lzh_silver.py (same logic, English parameters). Carried over: shingle leak exclusion
against EVERY gold train/dev/test sentence, exact-duplicate removal, windows of ten contiguous sentences
(the gold corpora are `convert -n 10` docs of ~10 sentences), the RELEASED tokeniser, and a format PROFILE
measured from the gold corpus (never hard-coded) written to <out>.profile.json.

SOURCE. Default: the local C4 `en` shard in the Hugging Face cache (allenai/c4, c4-train.00000-of-01024.json.gz, 356 317
documents, ODC-BY + Common Crawl terms of use). `--text FILE` takes any other plain text, one paragraph per line, one
document per blank-line-delimited block (Wikipedia / Gutenberg / StackExchange extracts go in that way).
SENTENCES. A rule splitter (en_common.split_sentences: boundary at . ! ? + closers before an upper-case/digit/opener,
abbreviation and initial exceptions; every line break is a boundary). It is NOT the teacher parser, so the silver
windows do not inherit the teacher's segmentation. Measured on gold dev+test (--measure-splitter): P 98.6, R 72.8; the
misses are gold sentences that carry no final mark or start lower-case, which the final-mark filter drops anyway.
SHINGLE. N lower-cased alphanumeric WORDS (default 8). See the README for the measured hit rates behind that choice.
PROFILE (gold train, measured, thresholds derived from it): tokens per sentence p1-p99; final-mark rate; URL/e-mail rate;
markup rate; unbalanced quote/bracket rate; all-caps rate; character inventory; window-level mean tokens per sentence and
final-mark rate (p1-p99 of gold windows). A rare-in-gold property (< --rare, default 5 %) becomes a rejection filter; a
common one does not. The saved docs hold WORDS only plus the RULE splitter's SENT_START; labels come from the teacher.
"""
import argparse
import collections
import glob
import gzip
import json
import pathlib
import random
import sys
import urllib.parse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import en_common as C   # noqa: E402

HF = pathlib.Path.home() / ".cache/huggingface/hub/datasets--allenai--c4/snapshots"


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q / 100 * (len(xs) - 1)))))]


def load_gold(nlp):
    """{split: [doc -> [(words, text), ...]]}"""
    return {s: list(C.gold_sentences(s, nlp)) for s in C.GOLD}


def gold_profile(gold, nlp):
    sents = [s for doc in gold["train"] for s in doc]
    n = len(sents)
    toks = [len(w) for w, _ in sents]
    chars = collections.Counter(c for _, t in sents for c in t)
    win_tok, win_fin = [], []
    for doc in gold["train"]:
        if len(doc) >= 5:
            win_tok.append(sum(len(w) for w, _ in doc) / len(doc))
            win_fin.append(sum(C.ends_final(t) for _, t in doc) / len(doc))
    p = dict(
        sentences=n, tokens=sum(toks),
        tok_p1=pct(toks, 1), tok_p99=pct(toks, 99), tok_mean=round(sum(toks) / n, 2),
        final_rate=round(sum(C.ends_final(t) for _, t in sents) / n, 4),
        url_rate=round(sum(bool(C.URL.search(t)) for _, t in sents) / n, 4),
        markup_rate=round(sum(bool(C.MARKUP.search(t)) for _, t in sents) / n, 4),
        unbalanced_rate=round(sum(not C.balanced(t) for _, t in sents) / n, 4),
        allcaps_rate=round(sum(C.allcaps(t) for _, t in sents) / n, 4),
        starts_upper_rate=round(sum(t[:1].isupper() for _, t in sents) / n, 4),
        digit_share=round(sum(c.isdigit() for _, t in sents for c in t) / max(1, sum(len(t) for _, t in sents)), 4),
        nonascii_char_types=sum(1 for c in chars if ord(c) > 127),
        win_tok_p1=round(pct(win_tok, 1), 2), win_tok_p99=round(pct(win_tok, 99), 2),
        win_final_p1=round(pct(win_fin, 5), 3), win_final_p50=round(pct(win_fin, 50), 3),
        sents_per_doc_mean=round(n / len(gold["train"]), 2),
        char_inventory=sorted(c for c, k in chars.items() if k >= 2),   # chars seen once are typos
    )
    return p


def gold_shingles(gold, n):
    sh = {}
    for split, docs in gold.items():
        s = set()
        for doc in docs:
            for w, _ in doc:
                s |= C.shingles(w, n)
        sh[split] = s
    return sh


class Filter:
    """Sentence-level filter driven by the gold profile. Counts rejections by reason."""

    def __init__(self, prof, gold_sh, rare=0.05, min_tok=None, max_tok=None, shingle=8, final_min=0.9):
        self.p, self.n, self.rare, self.final_min = prof, shingle, rare, final_min
        self.gold_all = set().union(*gold_sh.values())
        self.inv = set(prof["char_inventory"])
        self.min_tok = min_tok or max(4, prof["tok_p1"])
        self.max_tok = max_tok or prof["tok_p99"]
        self.seen = set()
        self.stats = collections.Counter()

    def __call__(self, text, words):
        S, p = self.stats, self.p
        S["total"] += 1
        if p["final_rate"] >= self.final_min and not C.ends_final(text):
            S["no_final"] += 1
        elif not self.min_tok <= len(words) <= self.max_tok:
            S["length"] += 1
        elif p["url_rate"] < self.rare and C.URL.search(text):
            S["url_email"] += 1
        elif p["markup_rate"] < self.rare and C.MARKUP.search(text):
            S["markup"] += 1
        elif p["unbalanced_rate"] < self.rare and not C.balanced(text):
            S["unbalanced"] += 1
        elif p["allcaps_rate"] < self.rare and C.allcaps(text):
            S["allcaps"] += 1
        elif p["starts_upper_rate"] >= 0.8 and not text[:1].isupper() and not text[:1] in C.OPENERS + "0123456789":
            S["lower_start"] += 1
        elif any(c not in self.inv for c in text):
            S["odd_char"] += 1
        elif C.shingles(words, self.n) & self.gold_all:
            S["gold_overlap"] += 1
        else:
            key = " ".join(w.lower() for w in words)
            if key in self.seen:
                S["duplicate"] += 1
            else:
                self.seen.add(key)
                S["kept"] += 1
                return True
        return False


def window_ok(win, prof):
    """win = [(words, text)] * 10; the window-level profile (lzh's pause-style filter, here token length and final-mark share)."""
    mt = sum(len(w) for w, _ in win) / len(win)
    fin = sum(C.ends_final(t) for _, t in win) / len(win)
    return prof["win_tok_p1"] <= mt <= prof["win_tok_p99"] and fin >= prof["win_final_p1"]


def c4_docs(paths, max_docs):
    n = 0
    for p in paths:
        for line in gzip.open(p, "rt", encoding="utf8"):
            j = json.loads(line)
            yield urllib.parse.urlparse(j["url"]).netloc.removeprefix("www."), j["text"].split("\n")
            n += 1
            if max_docs and n >= max_docs:
                return


def text_docs(paths):
    for p in paths:
        buf = []
        for line in open(p, encoding="utf8"):
            line = line.rstrip("\n")
            if line.strip():
                buf.append(line)
            elif buf:
                yield pathlib.Path(p).name, buf
                buf = []
        if buf:
            yield pathlib.Path(p).name, buf


def doc_sentences(lines, tok):
    for line in lines:
        for s in C.split_sentences(line.strip()):
            yield s, [t.text for t in tok(s)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--c4", nargs="*", default=None)
    ap.add_argument("--text", nargs="*", default=[])
    ap.add_argument("--max-docs", type=int, default=0, help="stop after this many source documents (0 = all)")
    ap.add_argument("--sentences", type=int, default=150000)
    ap.add_argument("--shingle", type=int, default=8)
    ap.add_argument("--per-doc", type=int, default=10)
    ap.add_argument("--max-windows-per-source-doc", type=int, default=3)
    ap.add_argument("--max-windows-per-domain", type=int, default=60)
    ap.add_argument("--rare", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--measure-splitter", action="store_true")
    ap.add_argument("--measure-leak", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--audit", type=int, default=0, help="print N random windows of the output")
    a = ap.parse_args()

    import spacy
    from spacy.tokens import Doc, DocBin
    nlp = spacy.blank("en")     # the released en tokeniser: spacy.Tokenizer.v1 with the English rules (config nlp.tokenizer; no custom code)
    tok = nlp.tokenizer
    c4 = a.c4 if a.c4 is not None else sorted(glob.glob(str(HF / "*/en/c4-train.00000-of-01024.json.gz")))
    gold = load_gold(nlp)

    if a.measure_splitter:
        tp = fp = fn = 0
        for split in ("dev", "test"):
            for doc in gold[split]:
                sents = [t for _, t in doc]
                gs, pos = set(), 0
                for s in sents:
                    pos += len(s) + 1
                    gs.add(pos)
                ps, pos = set(), 0
                for s in C.split_sentences(" ".join(sents)):
                    pos += len(s) + 1
                    ps.add(pos)
                tp += len(gs & ps); fp += len(ps - gs); fn += len(gs - ps)
        P, R = tp / (tp + fp), tp / (tp + fn)
        print(f"splitter on gold dev+test: P {100*P:.2f} R {100*R:.2f} F {200*P*R/(P+R):.2f}")
        return

    if a.measure_leak:
        rows = {}
        sample = []
        for _, lines in c4_docs(c4, a.max_docs or 20000):
            sample.extend(doc_sentences(lines, tok))
        print(f"candidate sentences: {len(sample):,}")
        for n in (4, 5, 6, 8, 10, 12, 15):
            sh = gold_shingles(gold, n)
            union = set().union(*sh.values())
            hit, anyhit = {k: 0 for k in sh}, 0
            for _, w in sample:
                cs = C.shingles(w, n)
                anyhit += bool(cs & union)
                for k, v in sh.items():
                    hit[k] += bool(cs & v)
            rows[n] = (anyhit, hit)
            print(f"n={n:2d}: any {100*anyhit/len(sample):6.3f} %   train {100*hit['train']/len(sample):6.3f}  dev {100*hit['dev']/len(sample):6.3f}  test {100*hit['test']/len(sample):6.3f}", flush=True)
        # GOLD against itself: dev+test sentences that share a shingle with TRAIN (the treebank's own near-duplication)
        for n in (5, 8, 12):
            sh = gold_shingles(gold, n)["train"]
            for sp in ("dev", "test"):
                sents = [w for doc in gold[sp] for w, _ in doc]
                print(f"gold {sp} sentences sharing an {n}-word shingle with train: {100*sum(bool(C.shingles(w, n) & sh) for w in sents)/len(sents):.2f} %")
        return

    prof = gold_profile(gold, nlp)
    gsh = gold_shingles(gold, a.shingle)
    flt = Filter(prof, gsh, a.rare, shingle=a.shingle)
    print("gold profile:", json.dumps({k: v for k, v in prof.items() if k != "char_inventory"}), flush=True)

    if a.selftest:
        return selftest(flt, prof, gold, tok)

    assert a.out, "--out is required"
    rng = random.Random(a.seed)
    windows, per_domain = [], collections.Counter()
    wstats = collections.Counter()

    def sources_iter():
        if c4:
            yield from c4_docs(c4, a.max_docs)
        yield from text_docs(a.text)

    for dom, lines in sources_iter():
        kept = [(t, w) for t, w in doc_sentences(lines, tok) if flt(t, w)]
        got = 0
        for i in range(0, len(kept) - a.per_doc + 1, a.per_doc):    # contiguous in the KEPT stream of one document
            win = [(w, t) for t, w in kept[i:i + a.per_doc]]
            if not window_ok(win, prof):
                wstats["window_profile"] += 1
            elif got >= a.max_windows_per_source_doc or per_domain[dom] >= a.max_windows_per_domain:
                wstats["cap"] += 1
            else:
                windows.append(win); got += 1; per_domain[dom] += 1
    print("sentence filter:", dict(flt.stats), "windows dropped:", dict(wstats), "candidate windows:", len(windows), flush=True)
    rng.shuffle(windows)
    windows = windows[: a.sentences // a.per_doc]

    db, n_tok = DocBin(attrs=["ORTH", "SPACY", "SENT_START"]), 0
    redo = 0
    for win in windows:
        words, spaces, starts = [], [], []
        for k, (_, text) in enumerate(win):
            sd = tok(text)
            for j, t in enumerate(sd):
                words.append(t.text); spaces.append(bool(t.whitespace_)); starts.append(j == 0)
            spaces[-1] = True          # one space between sentences (as in the gold docs)
        spaces[-1] = False
        # post-tokenisation re-check on the tokens the student will see (lzh/la lesson)
        if any(C.shingles([t.text for t in tok(t)], a.shingle) & flt.gold_all for _, t in win):
            redo += 1
            continue
        db.add(Doc(nlp.vocab, words=words, spaces=spaces, sent_starts=starts))
        n_tok += len(words)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    db.to_disk(out)
    n_docs = len(db)
    json.dump(dict(profile=prof, filter=dict(flt.stats), windows=dict(wstats), docs=n_docs, tokens=n_tok, recheck_dropped=redo,
                   shingle=a.shingle, domains=len(per_domain)), open(str(out) + ".profile.json", "w"), indent=1)
    print(f"wrote {out}: {n_docs} docs, ~{n_docs * a.per_doc} sentences, {n_tok} tokens, {len(per_domain)} domains", flush=True)
    if a.audit:
        docs = list(db.get_docs(nlp.vocab))
        for d in rng.sample(docs, min(a.audit, len(docs))):
            print("---", d.text[:600])


def selftest(flt, prof, gold, tok):
    """Every filter must fire on a synthetic input built from real gold sentences re-used as an edition would."""
    base = [t for doc in gold["test"] for _, t in doc if 8 <= len(t.split()) <= 20 and C.ends_final(t)]
    leak = base[5]
    cases = {
        "gold_overlap": "Honestly, " + leak[0].lower() + leak[1:],           # a gold sentence with a new first word, re-cased
        "no_final": "this is a perfectly ordinary sentence about the weather in town today and nothing else",
        "url_email": "You can reach the committee at the following address: http://example.org/committee/page for details.",
        "markup": "The committee <b>met</b> on Tuesday and decided to postpone the vote until the next quarter.",
        "unbalanced": "The committee (which met on Tuesday decided to postpone the vote until the next quarter.",
        "allcaps": "THE COMMITTEE MET ON TUESDAY AND DECIDED TO POSTPONE THE VOTE UNTIL NEXT QUARTER.",
        "length": "Too short.",
        "odd_char": "The committee met on Tuesday ☃ and decided to postpone the vote until the next quarter.",
        "lower_start": "the committee met on Tuesday and decided to postpone the vote until the next quarter.",
    }
    ok = True
    strict = Filter(prof, gold_shingles(gold, flt.n), flt.rare, shingle=flt.n, final_min=0.5)   # gold rate 0.84 < 0.9, so force it on
    for reason, s in cases.items():
        f = strict if reason == "no_final" else flt
        before = f.stats[reason]
        r = f(s, [t.text for t in tok(s)])
        fired = f.stats[reason] > before
        print(f"{reason:13s} rejected={not r} fired={fired}")
        ok &= (not r) and fired
    good = "The committee met on Tuesday and decided to postpone the vote until the next quarter."
    r1, r2 = flt(good, [t.text for t in tok(good)]), flt(good, [t.text for t in tok(good)])
    print(f"clean accepted={r1}; same sentence again rejected as duplicate={not r2 and flt.stats['duplicate'] > 0}")
    ok &= r1 and not r2 and flt.stats["duplicate"] > 0
    # window filter: ten very short sentences, and ten very long ones
    short = [(["Yes", "."], "Yes.")] * 10
    long_ = [(["w"] * 80, "w " * 80 + ".")] * 10
    unfinal = [(["a"] * 15, "a " * 15)] * 10
    for name, w in (("window_short", short), ("window_long", long_), ("window_no_final", unfinal)):
        bad = not window_ok(w, prof)
        print(f"{name:15s} rejected={bad}")
        ok &= bad
    # sentence splitter
    sp = C.split_sentences("Dr. Smith went to Washington D.C. on Monday. He met Mr. Jones at five. They talked. \"Really?\" she asked.")
    print("splitter:", sp)
    ok &= len(sp) == 4
    print("SELFTEST", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
