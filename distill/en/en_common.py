"""Shared helpers for the en distillation: gold corpus paths, a rule sentence splitter that does NOT use the
parser, word-level shingles, and the format predicates the silver profile is built from."""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
G = "corpus_en_gum_vnrulings7/en_ewtgum-sud-{}.relabeled_ext.udep_resolved.agreefix.spacy"
GOLD = {s: G.format(s) for s in ("train", "dev", "test")}

FINAL = ".!?"
CLOSERS = "\"'”’)]}»›"
OPENERS = "\"'“‘([{«‹"
ABBREV = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "vs", "etc", "inc", "ltd", "co", "corp", "gen", "col", "lt",
          "sgt", "capt", "gov", "sen", "rep", "rev", "hon", "fig", "no", "nos", "vol", "ca", "approx", "dept", "est", "ft",
          "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "e.g", "i.e", "u.s", "u.k",
          "a.m", "p.m", "ph.d", "al", "cf", "ed", "eds", "pp", "p", "ave", "blvd", "rd"}
# a candidate boundary: sentence-final mark (+ closers), whitespace, then something that can open a sentence
_CAND = re.compile(r"""([.!?]+[\"'”’)\]}»›]*)\s+(?=[\"'“‘(\[{«‹]*[A-Z0-9])""")
_WORD_BEFORE = re.compile(r"([A-Za-z.]+)$")


def split_sentences(line):
    """Rule-based splitter (no model). A line is one paragraph. Returns the sentence strings."""
    out, start = [], 0
    for m in _CAND.finditer(line):
        head = line[start:m.start(1)] + m.group(1)[:1]
        mark = m.group(1)
        if mark[0] == ".":
            w = _WORD_BEFORE.search(line[start:m.start(1)])
            if w:
                tok = w.group(1).lower().rstrip(".")
                if tok in ABBREV or (len(tok) == 1 and w.group(1).isupper()) or re.fullmatch(r"([a-z]\.)+[a-z]?", w.group(1).lower()):
                    continue
        out.append(line[start:m.end(1)].strip())
        start = m.end()
    tail = line[start:].strip()
    if tail:
        out.append(tail)
    return [s for s in out if s]


def shingles(words, n):
    """Word-level shingles of lower-cased alphanumeric tokens (punctuation, case and spacing do not hide a copy)."""
    w = [x for x in (re.sub(r"[^\w]", "", t.lower()) for t in words) if x]
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def ends_final(text):
    t = text.rstrip()
    while t and t[-1] in CLOSERS:
        t = t[:-1]
    return bool(t) and t[-1] in FINAL + "…"


def balanced(text):
    pairs = {")": "(", "]": "[", "}": "{"}
    st = []
    for c in text:
        if c in "([{":
            st.append(c)
        elif c in pairs:
            if not st or st.pop() != pairs[c]:
                return False
    if st:
        return False
    return text.count("“") == text.count("”") and text.count('"') % 2 == 0


URL = re.compile(r"https?://|www\.|\b[\w.+-]+@[\w-]+\.[\w.]+|\b\w+\.(com|org|net|edu|gov|io)\b", re.I)
MARKUP = re.compile(r"<[^>]{1,40}>|&[a-z]+;|\{\{|\}\}|\[\[|\]\]|\\n|\|")


def allcaps(text):
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 8 and sum(c.isupper() for c in letters) / len(letters) > 0.6


def gold_sentences(split, nlp):
    """Yield (list of words, text) per gold sentence, in document order, grouped per doc: yields lists of sentences."""
    from spacy.tokens import DocBin
    for d in DocBin().from_disk(ROOT / GOLD[split]).get_docs(nlp.vocab):
        yield [([t.text for t in s], s.text_with_ws.strip()) for s in d.sents]
