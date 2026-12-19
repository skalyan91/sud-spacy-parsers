"""Token-level diff of two .spacy corpora (words, heads, deprels, tags, lemmas, morph, sent starts).
usage: diff_ko_corpora.py A.spacy B.spacy"""
import sys
from spacy.tokens import DocBin
from spacy.vocab import Vocab

def toks(p):
    out = []
    for d in DocBin().from_disk(p).get_docs(Vocab()):
        for t in d:
            out.append((t.text, t.head.i - d[0].i if False else t.head.i, t.dep_, t.tag_, t.pos_, t.lemma_, str(t.morph), t.is_sent_start))
    return out

a, b = toks(sys.argv[1]), toks(sys.argv[2])
print(f"tokens A={len(a)} B={len(b)}")
if len(a) != len(b):
    sys.exit("different token counts")
cols = ["text", "head", "dep", "tag", "pos", "lemma", "morph", "sent_start"]
n = {c: 0 for c in cols}; anyd = 0
for x, y in zip(a, b):
    d = False
    for i, c in enumerate(cols):
        if x[i] != y[i]:
            n[c] += 1; d = True
    anyd += d
print("tokens differing:", anyd, {k: v for k, v in n.items() if v})
