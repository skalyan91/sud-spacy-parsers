"""Clauses of a dependency tree (sa): which tokens head a clause, and the clause each token belongs to.
heads 1-based (0 = root), labels, readings 'POS|Feat=V|...', lemmas; works on gold and on predicted trees alike."""
CLAUSAL_SUB = {"relcl", "tcl", "ccomp", "cond", "lcl", "crel", "concess"}
def _feats(r):
    p, *f = r.split("|"); return p, dict(x.split("=", 1) for x in f if "=" in x)
def clause_heads(heads, labels, readings, lemmas):
    n = len(heads); kids = [[] for _ in range(n)]
    for i, h in enumerate(heads):
        if h: kids[h - 1].append(i)
    memo = {}
    def isc(i, depth=0):
        if i in memo: return memo[i]
        memo[i] = False                                   # guards cycles in a bad tree
        h, l = heads[i], labels[i]; b, _, sub = l.partition("@"); p, f = _feats(readings[i])
        r = (h == 0 or b == "parataxis" or sub in CLAUSAL_SUB
             or (p in ("VERB", "AUX") and ("Mood" in f or f.get("VerbForm") == "Conv") and b not in ("comp:aux", "flat", "compound"))
             or (b == "conj:coord" and h and depth < 50 and isc(h - 1, depth + 1))
             or (b == "comp:obj" and h and lemmas[h - 1] == "iti" and (p in ("VERB", "AUX") or kids[i])))
        memo[i] = r; return r
    return [isc(i) for i in range(n)]
def clause_of(heads, labels, readings, lemmas):
    """per token: index of the head of its clause (the token itself if it heads one)"""
    c = clause_heads(heads, labels, readings, lemmas); out = []
    for i in range(len(heads)):
        j, k = i, 0
        while not c[j] and heads[j] and k < len(heads): j = heads[j] - 1; k += 1
        out.append(j)
    return out
def boundaries(heads, labels, readings, lemmas):
    """per gap i (between token i and i+1): 1 if the two tokens are in different clauses"""
    c = clause_of(heads, labels, readings, lemmas); return [int(c[i] != c[i + 1]) for i in range(len(c) - 1)]
