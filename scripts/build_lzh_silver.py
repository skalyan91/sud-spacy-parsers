#!/usr/bin/env python
"""Pick clean punctuated kanripo text for teacher pseudo-labelling and tokenise it with the RELEASED segmenter.

    build_lzh_silver.py --out silver_lzh/silver_words.spacy [--sentences 120000]

SOURCE. The raw kanripo repositories (`assets_kanripo/KR*/KR*_NNN.txt`), NOT `corpus_lzh_kanripo_leakfree.txt`:
that file is the unpunctuated MLM corpus (32 k of its 2 M lines carry a 。). Buddhist volumes (KR6, 7 M lines)
are left out: translationese is a poor match for the Kyoto treebank's pre-Han to Tang prose. KR1-3 and KR5
(classics, histories, philosophers, Daoist) are taken whole; KR4 (collected works) fills the remainder.

CLEAN means: no sentence shares an N-character (punctuation-stripped) shingle with ANY gold sentence in the
Kyoto train/dev/test corpora. Dev/test overlap is the leak that matters (the student would be trained on a
teacher label for a test sentence); train overlap is dropped as well, so the silver set is purely NEW text and
the gold/silver mix has no duplicated sentences. Text adjacent to the treebank's own works survives, which is
the domain the student has to parse.

PUNCTUATION PROFILE. Many kanripo texts use 。 for every clause pause (0.17 pause marks per final mark across a first
unfiltered draw; the gold corpus after the pause-period data fix has 1.19). The teacher breaks a sentence at every 。,
so those texts would teach the student to parse clause fragments as sentences. Windows outside
`--min-commas`..`--max-commas` pause marks per final mark are dropped.

Also dropped: lines carrying anything but Han characters and CJK punctuation (markup, Latin, digits),
sentences with ideographic-description sequences or circled-digit placeholders (kanripo's stand-ins for
characters outside Unicode, which the BERT vocabulary cannot read), sentences outside `--min/max-chars`, and
exact duplicates. Output docs hold WORDS only (the segmenter's tokens), ten contiguous sentences per doc
to match the gold corpus's `convert -n 10` layout; labels come from the teacher in the next step.
"""
import argparse
import pathlib
import random
import re
import sys
import unicodedata

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

FINAL = set("。．.！？!?")
CLOSERS = set("」』”’）)》")
PAUSE = set("，、；：")
PUNCT = set("，。、；：？！「」『』“”‘’《》〈〉（）．·—")
TAG = re.compile(r"<[^>]*>|¶")


def keep_letters(s):
    return "".join(c for c in s if unicodedata.category(c)[0] in "LN" and not "⿰" <= c <= "⿿")


def shingles(s, n):
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def plain_line(raw):
    """The line's text if it is running prose, else None."""
    line = TAG.sub("", raw).strip()
    if not line or line[0] in "#*":
        return None
    if any(not (unicodedata.category(c) == "Lo" or c in PUNCT) for c in line):
        return None
    return line


def file_sentences(path):
    """Sentences of one file, cut after a run of final marks plus trailing closers; a blank, heading or
    markup line ends the running sentence (a title has no mark and must not glue to the next paragraph)."""
    buf = []
    for raw in open(path, encoding="utf8", errors="replace"):
        line = plain_line(raw)
        if line is None:
            buf = []
            continue
        buf.extend(line)
        j = len(buf)
        while j > 0 and buf[j - 1] in CLOSERS:
            j -= 1
        if j > 0 and buf[j - 1] in FINAL:
            yield "".join(buf)
            buf = []
        elif len(buf) > 300:
            buf = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kanripo", default="assets_kanripo")
    ap.add_argument("--gold-dir", default="corpus_lzh_trad_pf")
    ap.add_argument("--seg", default="build_sud/work_lzh.seg", help="a packaged lzh pipeline whose tokenizer is the released segmenter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sentences", type=int, default=120000)
    ap.add_argument("--shingle", type=int, default=10)
    ap.add_argument("--max-chars", type=int, default=120)
    ap.add_argument("--min-chars", type=int, default=6)
    ap.add_argument("--per-doc", type=int, default=10)
    ap.add_argument("--min-commas", type=float, default=0.6, help="pause marks per final mark, window level; gold train is 1.19")
    ap.add_argument("--max-commas", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import seg_code  # noqa: F401  (registers the tokenizers)
    import spacy
    from spacy.tokens import Doc, DocBin

    nlp = spacy.load(a.seg)
    gold_sh = set()
    for part in ("train", "dev", "test"):
        p = next(pathlib.Path(a.gold_dir).glob(f"*-{part}.*.spacy"))
        for d in DocBin().from_disk(p).get_docs(nlp.vocab):
            gold_sh |= shingles(keep_letters("".join(t.text for t in d)), a.shingle)
        print(f"gold {part}: shingles so far {len(gold_sh):,}", flush=True)

    rng = random.Random(a.seed)
    seen = set()
    stats = dict(total=0, ids=0, len=0, gold=0, dup=0, pause_style=0)
    windows = {"core": [], "collected": []}   # lists of per-doc sentence lists
    root = pathlib.Path(a.kanripo)
    for path in sorted(root.glob("KR[1-5]*/KR*_*.txt")):
        group = "collected" if path.name.startswith("KR4") else "core"
        kept = []
        for s in file_sentences(path):
            stats["total"] += 1
            k = keep_letters(s)
            if any("⿰" <= c <= "⿿" or c in "①②③④⑤⑥⑦⑧⑨⑩" for c in s):
                stats["ids"] += 1
            elif not a.min_chars <= len(k) <= a.max_chars:
                stats["len"] += 1
            elif shingles(k, a.shingle) & gold_sh:
                stats["gold"] += 1
            elif k in seen:
                stats["dup"] += 1
            else:
                seen.add(k)
                kept.append(s)
        for i in range(0, len(kept) - a.per_doc + 1, a.per_doc):   # contiguous, within one file
            win = kept[i:i + a.per_doc]
            text = "".join(win)
            finals = sum(c in FINAL for c in text)
            ratio = sum(c in PAUSE for c in text) / max(1, finals)
            if not a.min_commas <= ratio <= a.max_commas:   # 。-only texts use 。 as a PAUSE; the gold fix turned those into commas
                stats["pause_style"] += 1
                continue
            windows[group].append(win)
    print("sentence filter:", stats, {g: len(w) * a.per_doc for g, w in windows.items()}, flush=True)

    n_docs = a.sentences // a.per_doc
    core = windows["core"]
    rng.shuffle(core)
    core = core[:n_docs]
    coll = windows["collected"]
    rng.shuffle(coll)
    chosen = core + coll[: n_docs - len(core)]
    rng.shuffle(chosen)
    print(f"docs: core {len(core)}, collected {len(chosen) - len(core)}", flush=True)

    db, n_tok = DocBin(attrs=["ORTH", "SPACY"]), 0
    for i, win in enumerate(chosen):
        words = [t.text for t in nlp.tokenizer("".join(win))]
        db.add(Doc(nlp.vocab, words=words, spaces=[False] * len(words)))
        n_tok += len(words)
        if i % 2000 == 0:
            print(f"  tokenised {i}/{len(chosen)} docs", flush=True)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    db.to_disk(a.out)
    print(f"wrote {a.out}: {len(chosen)} docs, ~{len(chosen) * a.per_doc} sentences, {n_tok} tokens", flush=True)


if __name__ == "__main__":
    main()
