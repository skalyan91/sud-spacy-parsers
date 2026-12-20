#!/usr/bin/env python
"""Put `iti` over the whole quotation it closes (ruled by Siva, 2026-12-20).

THE TREEBANK lets iti govern only the LAST UNIT of a quotation. With one unit iti attaches to the verb of saying; with
several it takes the place of the last one in their chain, and the FIRST unit attaches to the verb:

    revatīr yajñapatim ity …      iti --flat--> revatīr,   iti --comp:obj--> yajñapatim

so the same word has a different head and relation depending on how long the quotation is. Here the chain is followed up
to its first unit; iti takes over that unit's head and relation, the first unit becomes the comp:obj of iti, and the last
unit gets back the place in the chain that iti was holding.

NOT TOUCHED
  - iti without a complement: it closes a list as `cc` (… brahmayajñaḥ iti), not a quotation.
  - a step that would climb into a quotation closed by an EARLIER iti (X iti saṃpreṣyati, Y iti vā).

`gold/sa_iti_roots.tsv` records the chains, read one by one, that run on into the narrative or into an earlier quotation.
"""
import pathlib

CHAIN = ("flat", "parataxis", "conj", "conj:coord", "conj:appos", "conj:dicto")
TABLE = pathlib.Path(__file__).resolve().parent.parent / "gold" / "sa_iti_roots.tsv"
base = lambda label: label.split("@")[0]


def load_table():
    """{sent_id: {iti index: index of the topmost unit of the quotation, or -1 = iti already governs all of it}}"""
    out = {}
    for r in open(TABLE, encoding="utf-8").read().splitlines()[1:]:
        sid, i, top = r.split("\t")[:3]
        out.setdefault(sid, {})[int(i)] = int(top)
    return out


def _under(heads, x, y):
    """is x a descendant of y (or y itself)?"""
    while True:
        if x == y:
            return True
        if heads[x] == x:
            return False
        x = heads[x]


def chain(i, lemmas, heads, labels):
    """[h, ..., top]: the units above iti in its chain, nearest first; [] if iti is not chained."""
    out, x = [], i
    while base(labels[x]) in CHAIN and heads[x] < x:
        y = heads[x]
        if lemmas[y] == "iti" or any(lemmas[k] == "iti" and _under(heads, y, k) for k in range(y + 1, x)):
            break
        out.append(y)
        x = y
    return out


def raise_iti(lemmas, heads, labels, decided=None):
    """heads: 0-based, a root points at itself. Returns new (heads, labels, {iti index: top index})."""
    H, L, done = list(heads), list(labels), {}
    n = len(H)
    for i, lem in enumerate(lemmas):
        if lem != "iti":
            continue
        comp = [k for k in range(i) if H[k] == i and base(L[k]) == "comp:obj"]
        up = chain(i, lemmas, H, L)
        if not comp or not up:
            continue
        top = (decided or {}).get(i, up[-1])
        if top < 0:
            continue
        if top not in up:
            raise ValueError(f"iti at {i}: {top} is not in its chain {up}")
        last = comp[-1]
        for k in range(i):                      # particles of the last unit that hung on iti
            if H[k] == i and k != last:
                H[k] = last
        H[last], L[last] = H[i], L[i]
        root, above, label = H[top] == top, H[top], L[top]
        H[top], L[top] = i, "comp:obj"
        H[i], L[i] = (i if root else above), label
        # OUTSIDE the quotation, though hung on a unit of it. A mantra chained by `flat` hangs from its first word, so
        # whatever that word governs to its left is not part of the mantra (tasya yājyānuvākye | agne …).
        if any(H[k] == top and base(L[k]) == "flat" for k in range(top + 1, i)):
            for k in range(top):
                if H[k] == top:
                    H[k] = i
        for k in range(i + 1, n):               # iti closes the quotation: nothing after it belongs inside
            if H[k] < i and _under(H, H[k], i):
                H[k] = i
        done[i] = top
    return H, L, done
