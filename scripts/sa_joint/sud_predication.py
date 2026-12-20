"""Which nominative is the subject of a clause with no verb, as a score on the arc-factored decoder's `subj` arcs (sa).

Within a stretch between two editorial marks that has no verb:
  direction  a logistic model, fitted on gold nominal clauses: the kind of each word (pronoun, relative or wh, noun, adjective), its
             place, the particle after it, and how often its lemma is a subject or a predicate elsewhere. Pronouns and topics are
             subjects; a word before vai/ha, and a lemma that usually predicates (tejas, santi), is the predicate.
  existence  two nominatives and no verb: in the treebank one is the predicate of the other 88 % of the time, so both directions gain.
Neither forbids anything: they add `w_dir` * log-odds and `w_two` to scores the parser already has."""
import json
import numpy as np
from sa_clause_cues import segments

DEM, PERS, REL = {"tad", "etad", "idam", "adas"}, {"mad", "tvad", "asmad", "yuṣmad"}, {"yad"}
WH, PW = {"ka", "kim", "katama", "katara", "kad"}, {"vai", "ha", "u", "hi"}
NOM = ("NOUN", "PROPN", "PRON", "ADJ", "NUM", "DET")
FEATS = ["pro", "rel", "noun", "adj", "first", "firstpw", "pw", "eva", "last", "initial", "plural", "lex"]
GIVEN = ["g1", "g3", "g10", "g20", "wasS", "wasP"]


def kind(t):
    return ("pro" if t.lemma_ in PERS | DEM else "rel" if t.lemma_ in REL | WH or t.pos_ == "PRON"
            else "noun" if t.pos_ in ("NOUN", "PROPN") else "adj")


def features(words, i, j, lex, loo=0, hist=None):
    """words[i] as the subject of words[j]; antisymmetric, so no intercept. `hist`: {lemma: "S"/"P"/"o"} of earlier sentences."""
    a, b, n = words[i], words[j], len(words)
    nxt = lambda k, w: k + 1 < n and words[k + 1].lemma_ in w
    def habit(t, role):
        s, p = lex.get(t.lemma_, (0, 0))
        s, p = s - loo * (role == 0), p - loo * (role == 1)
        return (s - p) / (s + p + 2.0)
    o, ka, kb = (1 if i < j else -1), kind(a), kind(b)
    f = [(ka == k) - (kb == k) for k in FEATS[:4]]
    pl = lambda t: t.morph.get("Number") == ["Plur"]
    f += [o, o * any(t.lemma_ in PW for t in words), nxt(i, PW) - nxt(j, PW), nxt(i, {"eva"}) - nxt(j, {"eva"}),
          (i == n - 1) - (j == n - 1), (i == 0) - (j == 0), pl(a) - pl(b), habit(a, 0) - habit(b, 1)]
    if hist is not None:
        near = lambda t, w: any(t.lemma_ in h for h in hist[-w:])
        was = lambda t, r: any(h.get(t.lemma_) == r for h in hist[-2:])
        f += [near(a, w) - near(b, w) for w in (1, 3, 10, 20)] + [was(a, r) - was(b, r) for r in "SP"]
    return f


class Predication:
    def __init__(self, w, lex, w_dir=1.0, w_two=1.0):
        self.w, self.lex, self.w_dir, self.w_two = np.asarray(w, "float64"), lex, w_dir, w_two

    def parts(self, doc, marks, hist=None):
        """[(dependent, head, log-odds, the only two nominatives?)] for the verbless stretches of `doc`"""
        out, T = [], list(doc)
        for a, b in segments(marks):
            W = T[a:b]
            if any(t.pos_ in ("VERB", "AUX") for t in W):
                continue
            N = [k for k, t in enumerate(W) if t.pos_ in NOM and t.morph.get("Case") == ["Nom"] and t.morph.get("Compound") != ["Yes"]]
            for i in N:
                for j in N:
                    if i != j:
                        out.append((a + i, a + j, float(np.dot(features(W, i, j, self.lex, hist=hist), self.w)), len(N) == 2))
        return out

    def bonus(self, doc, marks):
        B = np.zeros((len(doc) + 1, len(doc)))
        for d, h, v, two in self.parts(doc, marks):
            B[h + 1, d] += self.w_dir * np.clip(v, -4, 4) + self.w_two * two
        return B

    def to_disk(self, p):
        json.dump({"w": self.w.tolist(), "lex": self.lex, "w_dir": self.w_dir, "w_two": self.w_two}, open(p, "w"), ensure_ascii=False)

    @classmethod
    def from_disk(cls, p):
        d = json.load(open(p)); return cls(d["w"], {k: tuple(v) for k, v in d["lex"].items()}, d["w_dir"], d["w_two"])
