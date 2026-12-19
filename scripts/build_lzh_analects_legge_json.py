#!/usr/bin/env python3
"""Parse Legge's Confucian Analects (Gutenberg #4094) into book/chapter -> English text."""
import re, json, pathlib

ROMAN = {"I":1,"V":5,"X":10,"L":50,"C":100,"D":500,"M":1000}
def roman_to_int(s):
    s = s.upper()
    total, prev = 0, 0
    for ch in reversed(s):
        v = ROMAN.get(ch, 0)
        total += -v if v < prev else v
        prev = max(prev, v)
    return total

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "gold" / "lzh_analects_legge1861_pd.txt"
text = RAW.read_text(encoding="utf-8")

# Isolate the body (between the Gutenberg header/footer markers)
start = text.find("BOOK I.")
end = text.find("*** END OF")
body = text[start:end if end > 0 else len(text)]

# Split into books on lines starting with "BOOK <roman>."
book_pat = re.compile(r"^BOOK\s+([IVXLCDM]+)\.\s*(.*)$", re.MULTILINE)
book_matches = list(book_pat.finditer(body))
books = {}
for i, m in enumerate(book_matches):
    bnum = roman_to_int(m.group(1))
    bstart = m.end()
    bend = book_matches[i+1].start() if i+1 < len(book_matches) else len(body)
    books[bnum] = body[bstart:bend]

# Within each book, split into chapters on "CHAP. <roman>."
chap_pat = re.compile(r"CHAP(?:TER|\.)\s+([IVXLCDM]+)\.")
result = {}
for bnum, btext in books.items():
    matches = list(chap_pat.finditer(btext))
    chapters = {}
    for i, m in enumerate(matches):
        cnum = roman_to_int(m.group(1))
        cstart = m.end()
        cend = matches[i+1].start() if i+1 < len(matches) else len(btext)
        chunk = btext[cstart:cend]
        # This Gutenberg edition interleaves Chinese source blocks between English chapter
        # blocks (not strictly 1:1 with the CHAP. markers, which only mark English chunks) --
        # strip any stray CJK text/brackets that lands inside an English chapter's span.
        chunk = re.sub(r"【[^】]*】", " ", chunk)
        chunk = re.sub(r"[　-〿㐀-鿿豈-﫿＀-￯]+", " ", chunk)
        # Clean whitespace
        chunk = re.sub(r"\s+", " ", chunk).strip()
        chapters[cnum] = chunk
    result[bnum] = chapters

out = ROOT / "gold" / "lzh_analects_legge_by_book_chapter.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
nchap = sum(len(v) for v in result.values())
print(f"books: {len(result)}, chapters: {nchap}")
for b in sorted(result)[:3]:
    print(b, sorted(result[b])[:5])
