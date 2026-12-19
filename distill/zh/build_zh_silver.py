#!/usr/bin/env python
"""Pick clean TRADITIONAL Chinese text for teacher pseudo-labelling and tokenise it with the RELEASED zh tokeniser.

    .venv/bin/python distill/zh/build_zh_silver.py --text 'silver_zh_raw/*.txt' --out silver_zh/silver_words.spacy \
        [--sentences 120000] [--stats-out silver_zh/silver_stats.json]

Adapted from scripts/build_lzh_silver.py, same four filters, zh-appropriate:
  LEAK    no sentence may share a 10-letter shingle (Han + digits + Latin, punctuation stripped) with ANY gold
          sentence of corpus_zh_trad train/dev/test (the spaCy files the shipped arm trains/scores on).
  DEDUP   exact duplicates (letters only) dropped.
  LENGTH  8..100 letters per sentence (gold: mean 39, p5 16, p95 79).
  PROFILE windows of --per-doc contiguous kept sentences are kept only if pause marks (， 、 ； ：) per final mark
          (。 ！ ？) lie in --min-commas..--max-commas. MEASURED on the zh gold (relabeled_ext, 10-sentence windows):
          train 1.87 (p5 1.0 / p25 1.44 / med 1.8 / p75 2.2 / p95 2.9), dev 1.99, test 1.84 -> defaults 1.0..3.0.
          (lzh needed this because 。 was used as a clause pause; zh's risk is the opposite and subtler:
          Wikisource/old-style text uses 、 and ． for everything, news wire uses very short sentences.)
Zh-specific:
  * Gold uses FULL-WIDTH punctuation, ASCII digits and Latin letters (41 % of gold sentences contain ASCII
    alphanumerics), so those are allowed (unlike lzh), capped at --max-ascii-frac of a sentence's letters.
    Lines with kana, hangul, Cyrillic, ASCII , ; ? ! quotes, PUA / ideographic-description characters are dropped.
  * Script: each paragraph is converted s2tw ONLY if scripts/zh_script._looks_simplified says it is simplified
    (a blanket s2tw would corrupt traditional 皇后 -> 皇後 and the like). Then zh_script._PUNCT_MAP is applied,
    exactly as the released tokeniser does for simplified input.
  * Tokeniser: the released ZhTradTokenizer (char tagger + traditional jieba channel), loaded from a packaged zh
    wheel directory with every component excluded. Docs where any token fuses a sentence-final or pause mark
    with other characters are dropped. MEASURED: the released tokeniser glues a sentence-initial 。 onto the next
    word ('。他') in ~70 % of 10-sentence windows (gold has none); splitting leading marks off raises token F on
    gold-text windows 91.24 -> 91.68, so the builder REPAIRS that (peels leading marks) instead of dropping docs.
Output docs hold WORDS only (spaces=False), ten contiguous sentences per doc to match `convert -n 10`.
"""
import argparse
import glob
import json
import pathlib
import random
import re
import sys
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

FINAL = set("。！？")
CLOSERS = set("」』”’）》〉")
PAUSE = set("，、；：")
PUNCT = FINAL | CLOSERS | PAUSE | set("「『“‘（《〈·—…")
ASCII_OK = set(".-%/")
TAG = re.compile(r"<[^>]*>|\{\{[^}]*\}\}|\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")


def is_han(c):
    o = ord(c)
    return 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0x20000 <= o <= 0x2A6DF


def keep_letters(s):
    return "".join(c for c in s if unicodedata.category(c)[0] in "LN")


def shingles(s, n):
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def char_ok(c):
    return is_han(c) or c in PUNCT or (c.isascii() and (c.isalnum() or c in ASCII_OK))


def clean_line(raw, conv):
    """The paragraph's text if it is running prose, else None."""
    line = TAG.sub(lambda m: m.group(1) or "", raw).strip()
    if not line or line[0] in "#*=|!":
        return None
    s2t, t2s, looks_simplified, punct_map = conv
    if looks_simplified(line, s2t, t2s):
        line = "".join(punct_map.get(c, c) for c in s2t.convert(line))
    line = re.sub(r"(?<![A-Za-z0-9])\s+|\s+(?![A-Za-z0-9])", "", line)   # drop spaces except between ASCII words
    if any(c.isspace() for c in line) or any(not char_ok(c) for c in line):
        return None
    return line


def file_sentences(path, conv):
    buf = []
    for raw in open(path, encoding="utf8", errors="replace"):
        line = clean_line(raw, conv)
        if line is None:
            buf = []
            continue
        buf.extend(line)
        # cut after each run of final marks plus closers
        out, start, i = [], 0, 0
        while i < len(buf):
            if buf[i] in FINAL:
                j = i + 1
                while j < len(buf) and (buf[j] in FINAL or buf[j] in CLOSERS):
                    j += 1
                out.append("".join(buf[start:j]))
                start, i = j, j
            else:
                i += 1
        buf = buf[start:]
        yield from out
        if len(buf) > 300:
            buf = []
        if not line.rstrip("".join(CLOSERS)).endswith(tuple(FINAL)):   # paragraph with no final mark ends the sentence
            buf = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", nargs="+", required=True, help="files or globs of plain text, one paragraph per line")
    ap.add_argument("--gold", nargs="+", default=[f"corpus_zh_trad/zh_gsd-sud-{s}.relabeled_ext.spacy" for s in ("train", "dev", "test")])
    ap.add_argument("--seg", default="build_sud/zh/zh_sud_gsd-0.3.0/zh_sud_gsd/zh_sud_gsd-0.3.0",
                    help="a packaged zh pipeline directory whose tokenizer is the released one (any build_sud zh dir works: segmenter byte-identical)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats-out")
    ap.add_argument("--sentences", type=int, default=120000)
    ap.add_argument("--shingle", type=int, default=10)
    ap.add_argument("--min-chars", type=int, default=8)
    ap.add_argument("--max-chars", type=int, default=100)
    ap.add_argument("--max-ascii-frac", type=float, default=0.3)
    ap.add_argument("--per-doc", type=int, default=10)
    ap.add_argument("--min-commas", type=float, default=1.0, help="pause marks per final mark, window level; gold train 1.87, p5 1.0")
    ap.add_argument("--max-commas", type=float, default=3.0, help="gold p95 2.9")
    ap.add_argument("--max-per-file", type=int, default=0, help="cap windows per input file (0 = none) to stop one source dominating")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import seg_code  # noqa: F401  (registers sud.ZhTradTokenizer.v1 and friends)
    import spacy
    from spacy.tokens import Doc, DocBin
    import zh_script

    s2t, t2s = zh_script._converters()
    conv = (s2t, t2s, zh_script._looks_simplified, zh_script._PUNCT_MAP)
    nlp = spacy.load(a.seg, exclude=["tok2vec", "parser", "tok2vec_tag", "morphologizer", "lemmatizer", "tagger"])
    print("tokenizer:", type(nlp.tokenizer).__name__, flush=True)

    gold_sh = set()
    for p in a.gold:
        for d in DocBin().from_disk(p).get_docs(nlp.vocab):
            gold_sh |= shingles(keep_letters("".join(t.text for t in d)), a.shingle)
        print(f"gold {p}: shingles so far {len(gold_sh):,}", flush=True)

    rng = random.Random(a.seed)
    seen = set()
    stats = dict(total=0, len=0, ascii=0, gold=0, dup=0, pause_style=0, kept_sentences=0, windows=0)
    ratios, windows = [], []
    files = sorted({f for pat in a.text for f in glob.glob(pat)})
    for path in files:
        kept, nwin = [], []
        for s in file_sentences(path, conv):
            stats["total"] += 1
            k = keep_letters(s)
            if not a.min_chars <= len(k) <= a.max_chars:
                stats["len"] += 1
            elif sum(c.isascii() for c in k) > a.max_ascii_frac * len(k):
                stats["ascii"] += 1
            elif shingles(k, a.shingle) & gold_sh:
                stats["gold"] += 1
            elif k in seen:
                stats["dup"] += 1
            else:
                seen.add(k)
                kept.append(s)
        stats["kept_sentences"] += len(kept)
        for i in range(0, len(kept) - a.per_doc + 1, a.per_doc):
            win = kept[i:i + a.per_doc]
            text = "".join(win)
            ratio = sum(c in PAUSE for c in text) / max(1, sum(c in FINAL for c in text))
            ratios.append(ratio)
            if not a.min_commas <= ratio <= a.max_commas:
                stats["pause_style"] += 1
                continue
            nwin.append(win)
        rng.shuffle(nwin)
        windows.extend(nwin[:a.max_per_file] if a.max_per_file else nwin)
    stats["windows"] = len(windows)
    ratios.sort()
    if ratios:
        stats["window_ratio_quantiles_p5_25_50_75_95"] = [round(ratios[int(len(ratios) * q)], 2) for q in (.05, .25, .5, .75, .95)]
    print("sentence filter:", stats, flush=True)

    rng.shuffle(windows)
    chosen = windows[: a.sentences // a.per_doc]
    db, n_tok, fused, repaired = DocBin(attrs=["ORTH", "SPACY"]), 0, 0, 0
    bad = FINAL | PAUSE
    for i, win in enumerate(chosen):
        words = []
        for t in nlp.tokenizer("".join(win)):
            w = t.text
            while len(w) > 1 and w[0] in bad:   # REPAIR: the released tokeniser glues a sentence-initial 。 onto the next word
                words.append(w[0])              # ('。他'); gold always has the mark as its own token
                w = w[1:]
                repaired += 1
            words.append(w)
        if any(len(w) > 1 and any(c in bad for c in w) for w in words):   # still fused after the repair: tokeniser error
            fused += 1
            continue
        db.add(Doc(nlp.vocab, words=words, spaces=[False] * len(words)))
        n_tok += len(words)
        if i % 2000 == 0:
            print(f"  tokenised {i}/{len(chosen)} docs", flush=True)
    stats.update(docs=len(chosen) - fused, docs_dropped_fused_mark=fused, leading_marks_split=repaired, tokens=n_tok)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    db.to_disk(a.out)
    if a.stats_out:
        pathlib.Path(a.stats_out).write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(f"wrote {a.out}: {stats['docs']} docs, ~{stats['docs'] * a.per_doc} sentences, {n_tok} tokens "
          f"({fused} docs dropped for a fused boundary mark)", flush=True)


if __name__ == "__main__":
    main()
