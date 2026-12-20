#!/usr/bin/env python
"""Write <corpus>.marks.json beside each rl4 corpus: per doc, per token, the editorial mark that FOLLOWS it
(0 none, 1 comma = single danda within a verse or period, 2 fullStop). The Vedic treebank records them in MISC
(`Punctuation=`) and `spacy convert` drops MISC. Tokens stay as they are: the mark is a channel, not a word."""
import json, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_code  # noqa: F401,E402
import build_sa_udep_corpus as B  # noqa: E402
import spacy  # noqa: E402
from spacy.tokens import DocBin  # noqa: E402
KIND = {"fullStop": 2, "comma": 1}
for _, src, pairs in B.JOBS:
    src = src.replace("_rl3_", "_rl4_")
    ref = [r for a, _ in pairs for r in B.rows(a)]
    docs, k, out = list(DocBin().from_disk(src).get_docs(spacy.blank("xx").vocab)), 0, []
    other = set()
    for d in docs:
        m = []
        for s in d.sents:
            r = ref[k]; k += 1
            if len(r) != len(s):
                raise SystemExit(f"{src}: length differs at {s.text}")
            for t in r:
                x = re.search(r"Punctuation=(\w+)", t[9]); x = x and x[1]
                if x and x not in KIND:
                    other.add(x)
                m.append(KIND.get(x, 0))
        out.append(m)
    assert k == len(ref)
    p = src.replace(".spacy", ".marks.json"); json.dump(out, open(p, "w"))
    print(p, {v: sum(x.count(v) for x in out) for v in (0, 1, 2)}, "unmapped", other)
