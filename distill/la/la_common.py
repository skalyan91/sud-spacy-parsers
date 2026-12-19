"""Helpers shared by teacher_label_la.py and score_bare_la.py (new file; scripts/ untouched)."""


def crossing_arcs(sent):
    """Number of arcs in one sentence (a spaCy Span) that cross another arc. Roots (head == self) carry no arc."""
    arcs = [(min(t.i, t.head.i), max(t.i, t.head.i)) for t in sent if t.head.i != t.i]
    # O(n^2) is fine at sentence length; count each arc once if it crosses ANY other
    crossing = set()
    for i, (a, b) in enumerate(arcs):
        for j in range(i + 1, len(arcs)):
            c, d = arcs[j]
            if a < c < b < d or c < a < d < b:
                crossing.add(i)
                crossing.add(j)
    return len(crossing), len(arcs)


def nonproj_stats(docs):
    """(sentences, sentences with a crossing arc, arcs, crossing arcs) over whole multi-sentence docs."""
    ns = nsx = na = nax = 0
    for d in docs:
        for s in d.sents:
            c, a = crossing_arcs(s)
            ns += 1
            nsx += c > 0
            na += a
            nax += c
    return ns, nsx, na, nax
