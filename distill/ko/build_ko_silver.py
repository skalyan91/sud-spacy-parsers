#!/usr/bin/env python
"""Pick clean, gold-profiled Korean sentences for teacher pseudo-labelling and tokenise them with the RELEASED tokeniser.

    export MECAB_PATH=/opt/homebrew/lib/libmecab.dylib        # only for the analyser-coverage check
    .venv/bin/python distill/ko/build_ko_silver.py --out distill/ko/silver/silver_words.spacy \
        [--sources kaist,pud] [--text wiki_lines.txt ...] [--sentences 120000] [--shingle 12]

Adapted from scripts/build_lzh_silver.py. What carries over: shingle leak-exclusion against EVERY gold
train/dev/test sentence, exact-duplicate removal, the released tokeniser, and a punctuation/length PROFILE
measured from the gold corpus (lzh's lesson: unfiltered text taught the student to parse fragments).
What is Korean-specific:

SOURCES. Local, no download: the SUD v2.18 treebanks other than GSD, read for their `# text =` line only
(annotation discarded): Kaist (23 010 train sentences; newswire/literature), KSL (learner textbook, simple),
LittlePrince, PUD (Wikipedia/news translations). Anything else goes in as `--text FILE` (one paragraph or line
per row; split into sentences here), e.g. a Wikipedia extract. `--sources` defaults to kaist,pud.

UNIT. One SENTENCE per doc (not ten): the shipped ko arm is the single-sentence recipe (gold_preproc reader;
a separate senter does the segmentation at inference), so the student must see single sentences.

SHINGLE. N syllables (default 12) of the punctuation- and space-stripped text. Hangul is phonographic: 10
syllables is about two to three eojeol, so short shingles match shared phrases ("것으로 알려졌다")
rather than copied text. Measured on this repo (distill/ko/README.md): hit rate of other-treebank sentences on
GSD gold falls 20.4 % (n=6) -> 1.4 % (8) -> 0.11 % (10) -> 0.02 % (12) -> 0.00 % (14+), so 12 is the shortest
length on the plateau, where a hit is a copy, not a collocation.

PROFILE. Measured from the gold TRAIN sentences, written to <out>.profile.json, never hard-coded: tokens per
sentence p1-p99 (eojeol + marks, released tokeniser); sentence-final mark rate; commas per sentence; Hangul
share of letters; hanja share; digit share; Latin share; analyser-silent token share (mecab-ko returns
nothing); the character inventory (any non-Hangul character absent from gold is rejected: markup, emoji,
box drawing, ...). Window level (10 contiguous kept sentences from one source): mean tokens and mean commas per
sentence outside the gold WINDOW p1-p99 drops the window, which is what removes list-like or fragmentary
sources (the lzh pause-style filter).
"""
import argparse
import collections
import json
import pathlib
import random
import re
import sys
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

FINAL = set(".?!…。")
CLOSERS = set("\"'”’)」』》〉]")
COMMA = set(",、，")
OPEN_CLOSE = {"(": ")", "[": "]", "「": "」", "『": "』", "《": "》", "〈": "〉", "“": "”", "‘": "’"}
SPLIT = re.compile(r"(?<=[.?!])([\"'”’)」』》〉\]]*)\s+(?=[^\s])")
URL = re.compile(r"https?://|www\.|@[A-Za-z0-9_]+\.|\.(com|net|org|kr)\b", re.I)


def is_hangul(c):
    return "가" <= c <= "힣" or "ㄱ" <= c <= "ㅣ"


def is_hanja(c):
    return "一" <= c <= "鿿" or "㐀" <= c <= "䶿"


def keep_letters(s):
    return "".join(c for c in s if unicodedata.category(c)[0] in "LN")


def shingles(s, n):
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def split_sentences(par):
    """Rule split after . ? ! plus closers when whitespace follows. '3.5' and 'e.g.x' never split (no space)."""
    out, last = [], 0
    for m in SPLIT.finditer(par):
        out.append(par[last:m.start() + 1 + len(m.group(1))].strip())
        last = m.end()
    out.append(par[last:].strip())
    return [s for s in out if s]


def text_stats(s, toks, silent_share):
    letters = [c for c in s if unicodedata.category(c)[0] == "L"]
    nl = max(1, len(letters))
    body = [t for t in toks if not all(unicodedata.category(c)[0] == "P" or unicodedata.category(c)[0] == "S" for c in t)]
    tail = s.rstrip("".join(CLOSERS))
    return dict(
        n_tok=len(toks), n_body=len(body),
        final=float(bool(tail) and tail[-1] in FINAL),
        commas=sum(c in COMMA for c in s),
        hangul=sum(is_hangul(c) for c in letters) / nl,
        hanja=sum(is_hanja(c) for c in letters) / nl,
        digit=sum(c.isdigit() for c in s) / max(1, len(s)),
        latin=sum(("a" <= c.lower() <= "z") for c in letters) / nl,
        silent=silent_share)


def quantile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]


def balanced(s):
    stack = []
    for c in s:
        if c in OPEN_CLOSE:
            stack.append(OPEN_CLOSE[c])
        elif c in OPEN_CLOSE.values() and c not in OPEN_CLOSE:
            if not stack or stack.pop() != c:
                return False
    ok = not stack
    return ok and s.count('"') % 2 == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="training_ko_anbert_senter/model-best", help="a ko pipeline dir whose tokenizer is the released one")
    ap.add_argument("--gold-dir", default="corpus_ko_eojeol")
    ap.add_argument("--gold-glob", default="ko_gsd-sud-{part}.relabeled_ext.spacy")
    ap.add_argument("--treebanks", default="assets_sud218/sud-treebanks-v2.18")
    ap.add_argument("--sources", default="kaist,pud", help="comma list of kaist,ksl,littleprince,pud ('' for none)")
    ap.add_argument("--text", nargs="*", default=[], help="plain-text files, one paragraph/line per row")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sentences", type=int, default=120000)
    ap.add_argument("--shingle", type=int, default=12)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--no-analyser", action="store_true", help="skip the analyser-silent-share check")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import spacy
    from spacy.tokens import Doc, DocBin

    nlp = spacy.load(a.model, exclude=["tok2vec", "senter", "parser", "morphologizer", "lemmatizer", "tagger"])
    assert type(nlp.tokenizer).__name__ == "Tokenizer", "expected spaCy's rule Tokenizer (the eojeol arm)"
    analyse = None
    if not a.no_analyser:
        import ko_analyser
        analyse = ko_analyser.analyse            # raises AnalyserUnavailable if mecab-ko is absent: never silent

    def silent_share(toks):
        words = [t for t in toks if any(unicodedata.category(c)[0] in "LN" for c in t)]
        return sum(1 for t in words if not analyse(t)) / max(1, len(words)) if analyse and words else 0.0

    # ---- gold: shingles over EVERY sentence of train/dev/test; profile from TRAIN only
    gold_sh, gold_chars, prof_rows, gold_sents = set(), collections.Counter(), [], {}
    for part in ("train", "dev", "test"):
        p = pathlib.Path(a.gold_dir) / a.gold_glob.format(part=part)
        n = 0
        for d in DocBin().from_disk(p).get_docs(nlp.vocab):
            sents = list(d.sents) if d.has_annotation("SENT_START") else [d[:]]
            for s in sents:
                txt = s.text
                gold_sh |= shingles(keep_letters(txt), a.shingle)
                gold_chars.update(c for c in txt if not is_hangul(c))
                n += 1
                if part == "train":
                    toks = [t.text for t in s]
                    prof_rows.append(text_stats(txt, toks, silent_share(toks)))
                    gold_sents.setdefault("train", []).append(txt)
        print(f"gold {part}: {n} sentences, shingles so far {len(gold_sh):,}", flush=True)

    def band(key, lo=0.01, hi=0.99):
        v = [r[key] for r in prof_rows]
        return [quantile(v, lo), quantile(v, hi)]

    # window stats on gold: 10 contiguous train sentences
    W = a.window
    gw = [prof_rows[i:i + W] for i in range(0, len(prof_rows) - W + 1, W)]
    win = {k: [quantile([sum(r[k] for r in w) / W for w in gw], 0.01), quantile([sum(r[k] for r in w) / W for w in gw], 0.99)]
           for k in ("n_tok", "commas")}
    profile = dict(
        n_gold_train_sentences=len(prof_rows), shingle=a.shingle,
        n_tok=band("n_tok"), final_rate=sum(r["final"] for r in prof_rows) / len(prof_rows),
        commas_p99=quantile([r["commas"] for r in prof_rows], 0.99),
        hangul_min=band("hangul")[0], hanja_max=band("hanja")[1], digit_max=band("digit")[1],
        latin_max=band("latin")[1], silent_max=band("silent")[1], window=win,
        non_hangul_chars=len(gold_chars))
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(profile, open(a.out + ".profile.json", "w"), indent=1, ensure_ascii=False)
    print("profile:", json.dumps(profile, ensure_ascii=False), flush=True)
    need_final = profile["final_rate"] >= 0.9

    # ---- candidates
    def tb_sentences(name):
        d = {"kaist": "SUD_Korean-Kaist", "ksl": "SUD_Korean-KSL", "littleprince": "SUD_Korean-LittlePrince", "pud": "SUD_Korean-PUD"}[name]
        for f in sorted((pathlib.Path(a.treebanks) / d).glob("*.conllu")):
            for line in open(f, encoding="utf8"):
                if line.startswith("# text = "):
                    yield line[9:].strip()

    def text_sentences(path):
        for line in open(path, encoding="utf8", errors="replace"):
            yield from split_sentences(line.strip())

    sources = [(s, tb_sentences(s)) for s in a.sources.split(",") if s] + [(pathlib.Path(p).name, text_sentences(p)) for p in a.text]
    stats = collections.Counter()
    seen, windows = set(), []
    for name, it in sources:
        kept = []
        for s in it:
            stats[f"{name}:total"] += 1
            reason = None
            toks = [t.text for t in nlp.tokenizer(s)]
            st = text_stats(s, toks, silent_share(toks))
            k = keep_letters(s)
            if URL.search(s) or any(not is_hangul(c) and c not in gold_chars and c != " " for c in s):
                reason = "chars"                       # markup, URLs, symbols/emoji gold never shows
            elif not balanced(s):
                reason = "unbalanced"
            elif not profile["n_tok"][0] <= st["n_tok"] <= profile["n_tok"][1]:
                reason = "length"
            elif need_final and not st["final"]:
                reason = "no_final_mark"
            elif re.search(r"[.?!][\"'”’)」』]*\s+[가-힣A-Za-z0-9]", s):
                reason = "multi_sentence"
            elif st["commas"] > profile["commas_p99"]:
                reason = "commas"
            elif st["hangul"] < profile["hangul_min"] or st["hanja"] > profile["hanja_max"] \
                    or st["digit"] > profile["digit_max"] or st["latin"] > profile["latin_max"]:
                reason = "script_mix"
            elif st["silent"] > profile["silent_max"]:
                reason = "analyser_silent"
            elif shingles(k, a.shingle) & gold_sh:
                reason = "gold_overlap"
            elif k in seen:
                reason = "duplicate"
            if reason:
                stats[f"{name}:drop_{reason}"] += 1
                continue
            seen.add(k)
            kept.append((s, toks, st))
        for i in range(0, len(kept) - W + 1, W):      # contiguous windows within one source
            w = kept[i:i + W]
            ok = all(win[key][0] <= sum(x[2][key] for x in w) / W <= win[key][1] for key in win)
            if ok:
                windows.append((name, w))
            else:
                stats[f"{name}:drop_window"] += W
        stats[f"{name}:kept_sentences"] = sum(len(w) for n, w in windows if n == name)
    for k in sorted(stats):
        print(f"  {k:36s} {stats[k]:>8,}")
    rng = random.Random(a.seed)
    sents = [x for _, w in windows for x in w]
    rng.shuffle(sents)
    sents = sents[:a.sentences]

    db, n_tok = DocBin(attrs=["ORTH", "SPACY"]), 0
    for s, _, _ in sents:
        d = nlp.tokenizer(s)
        db.add(Doc(nlp.vocab, words=[t.text for t in d], spaces=[bool(t.whitespace_) for t in d]))
        n_tok += len(d)
    db.to_disk(a.out)
    json.dump(dict(stats), open(a.out + ".report.json", "w"), indent=1)
    print(f"wrote {a.out}: {len(sents)} one-sentence docs, {n_tok} tokens", flush=True)


if __name__ == "__main__":
    main()
