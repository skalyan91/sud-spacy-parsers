"""What the arc-factored sa parser knows about clauses beyond the words: editorial marks, and cues to where the predicate is.

MARKS (`doc.user_data["sa_marks"]`, per token 0/1/2 = nothing / single danda or comma / full stop AFTER it). Two uses: each token
tells the encoder which marks stand before and after it, and each candidate arc which marks it crosses. A mark is evidence, not a
rule: 10 % of the sentences in the treebank end without one and 14 % have a full stop inside (a verb, then the mantra it quotes).

CUES, read off the PREDICTED tags within the stretch between two marks:
  clause   a finite verb no subordinator accounts for / only subordinate finite verbs / a participle or gerundive / no verb at all;
           with a wh-word; whether the stretch before has a main verb (from which this one may be gapped)
  role     stands before hi/vai/..., is a wh-word or demonstrative, is one of several nominatives and agrees with another
  parallel repeats the cases of the stretch before it, or alternates cases within its own (agnina daksinam, somena praticim)

They travel to the encoder in DEP, ENT_ID and ENT_KB_ID, which nothing has set before the parser runs: always on a private copy.
"""
import numpy as np

SUB = {"yad", "yathā", "yadi", "yatra", "yadā", "yāvat", "ced", "yatas", "yarhi", "yatama", "yatara"}
WH = {"ka", "kim", "katama", "katara", "kati", "kva", "katham", "kutra", "kutas", "kad", "kīdṛś", "kadā", "kasmāt"}
PART = {"hi", "vai", "u", "ha", "khalu", "eva", "tu", "nu", "sma"}
DEM = {"tad", "etad", "idam", "adas"}
N_PAIR = 13


def marks_of(doc):
    m = doc.user_data.get("sa_marks")
    return list(m) if m is not None and len(m) == len(doc) else [0] * len(doc)


def segments(marks):
    out, a = [], 0
    for i, m in enumerate(marks):
        if m:
            out.append((a, i + 1)); a = i + 1
    if a < len(marks):
        out.append((a, len(marks)))
    return out


def stamp(doc, cues=True):
    """Write the channels onto `doc` (a private copy)."""
    M = marks_of(doc)
    for i, t in enumerate(doc):
        t.dep_ = f"m{M[i - 1] if i else 3}{M[i] if i < len(M) - 1 else 3 + M[i]}"
    if not cues:
        return doc
    case = [(t.morph.get("Case") or [""])[0] for t in doc]
    agr = [(t.morph.get("Number"), t.morph.get("Gender")) for t in doc]
    lem, pos = [t.lemma_ for t in doc], [t.pos_ for t in doc]
    form = [(t.morph.get("VerbForm") or [""])[0] for t in doc]
    verb = [p in ("VERB", "AUX") for p in pos]
    prev_main, prev_cases = False, []
    for a, b in segments(M):
        R = range(a, b)
        fin = [i for i in R if verb[i] and not form[i]]
        sub = [i for i in R if lem[i] in SUB and pos[i] not in ("VERB", "NOUN")]
        free = len(fin) - sum(1 for s in sub if any(f > s for f in fin))
        kind = ("main" if free > 0 else "sub") if fin else "ptc" if any(verb[i] and form[i] in ("Part", "Gdv") for i in R) else "none"
        wh = any(lem[i] in WH and pos[i] != "NOUN" for i in R)
        nom = [i for i in R if case[i] == "Nom"]
        content = [i for i in R if case[i] and pos[i] in ("NOUN", "PROPN", "PRON", "ADJ", "NUM")]
        seq = [case[i] for i in content]
        for i in R:
            t = doc[i]
            t.ent_id_ = f"{kind}{int(wh)}{int(prev_main)}{int('na' in lem[a:b])}"
            role = "W" if lem[i] in WH else "D" if lem[i] in DEM else ""
            if i + 1 < b and lem[i + 1] in PART:
                role += "p"
            if i in nom:
                k = nom.index(i)
                role += f"n{min(k, 2)}{min(len(nom) - 1 - k, 2)}" + ("a" if any(j != i and agr[j] == agr[i] for j in nom) else "")
            par = ""
            if i in content:
                k = content.index(i)
                if kind != "main" and prev_cases and k < len(prev_cases) and seq[k] == prev_cases[k]:
                    par = "g"
                alt = lambda x: x >= 0 and x + 3 < len(seq) and seq[x:x + 2] == seq[x + 2:x + 4] and seq[x] != seq[x + 1]
                if any(alt(x) for x in range(k - 3, k + 1)):
                    par += f"x{int(alt(k) or alt(k - 1))}"
            t.ent_kb_id_ = f"{role}|{par}"
        prev_main, prev_cases = kind == "main", seq
    return doc


def pair_buckets(marks, cbp=None, lemmas=None, cb_codes=True):
    """(n+1, n): which marks lie between head and dependent. 0 = the root row; else 1 + min(full stops, 2)*2 + any comma, and
    the same again when the head follows."""
    n = len(marks); B = np.zeros((n + 1, n), dtype=np.int64)
    full = np.concatenate([[0], np.cumsum([m == 2 for m in marks])]); com = np.concatenate([[0], np.cumsum([m == 1 for m in marks])])
    i = np.arange(n); h, d = i[:, None], i[None, :]; lo, hi = np.minimum(h, d), np.maximum(h, d)
    f, c = full[hi] - full[lo], com[hi] - com[lo]                # marks AFTER lo..hi-1
    B[1:] = 1 + np.minimum(f, 2) * 2 + (c > 0) + 6 * (h > d)
    if cbp is None:
        return B if lemmas is None else B * N_CORR_CODES + _corr_codes(lemmas, np.zeros((max(n - 1, 0), 2)), h, d)
    # PREDICTED boundaries (scripts/sa_joint/cbclf.py): per gap P(clause), P(sentence); the arc's expected number of each it
    # crosses, rounded (clause 0-3, sentence 0-2), multiplies the mark bucket: N_MARK_BINS * N_CB_CODES bins in all.
    cbp = np.asarray(cbp, dtype="float64").reshape(-1, 2) if len(cbp) == max(n - 1, 0) and n > 1 else np.zeros((max(n - 1, 0), 2))
    c1 = np.concatenate([[0.0], np.cumsum(cbp[:, 0])]); c2 = np.concatenate([[0.0], np.cumsum(cbp[:, 1])])
    k1 = np.minimum(np.rint(c1[hi] - c1[lo]), 3).astype(np.int64); k2 = np.minimum(np.rint(c2[hi] - c2[lo]), 2).astype(np.int64)
    out = B.copy()
    if cb_codes:
        out[1:] = B[1:] * N_CB_CODES + k1 * 3 + k2
    if lemmas is not None:
        out = out * N_CORR_CODES + _corr_codes(lemmas, cbp, h, d)
    return out


# Relative clauses: the relative word (yad, ...) sits inside the clause and the clause hangs on a correlative in the
# main clause (tad, ...): 1 219 of 1 620 training mod@relcl arcs have one of CORR as head, 1 481 have yad inside.
REL = frozenset({"yad", "yatra", "yatas", "yarhi", "yasmāt", "yāvat"})
CORR = frozenset({"tad", "etad", "idam", "enad", "adas", "tāvat", "tatas", "tatra"})


def _corr_codes(lemmas, cbp, h, d):
    """(n+1, n) codes 0-7, root row 0: head is a correlative (4) / a relative word lies in the dependent's clause (2) / the
    head lies outside the dependent's clause (1); clauses from the expected number of predicted boundaries (P(clause) +
    P(sentence) per gap; under 0.5 between two words = same clause)."""
    n = len(lemmas); out = np.zeros((n + 1, n), dtype=np.int64)
    if n == 0:
        return out
    cbp = np.asarray(cbp, dtype="float64").reshape(-1, 2) if len(cbp) == n - 1 else np.zeros((n - 1, 2))
    c = np.concatenate([[0.0], np.cumsum(cbp.sum(1))])
    rel = np.array([l in REL for l in lemmas]); hc = np.array([l in CORR for l in lemmas])
    same = np.abs(c[:, None] - c[None, :]) < 0.5
    dy = (same & rel[None, :]).any(1)
    out[1:] = hc[h] * 4 + dy[d] * 2 + (~same[h, d])
    return out


N_MARK_BINS = 13
N_CB_CODES = 12
N_CORR_CODES = 8
