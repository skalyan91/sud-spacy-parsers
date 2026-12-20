"""Joint choice of morphological reading and tree, for `sud_arcfactored_parser`. numpy only.

Each token has a variable over its most probable morphologiser readings and one over (head, label). The
biaffine scores are added to a morphology-pair score evaluated for every surviving (dependent reading,
head reading); a few rounds of loopy belief propagation give marginals over arcs and readings, and the
tree is decoded from the arc marginals. `scripts/sa_joint/` trains it (torch); `export.py` there writes the
.npz this reads. docs/sanskrit.md has the measurements.

It replaces the single-reading `sud_morph_pair` scorer rather than adding to it, and reuses its tables.

WHERE THE READINGS COME FROM. spaCy keeps only the winning label, so the score table is recomputed from
the morphologiser's own model. Its listener reads `doc.tensor`, so that is one linear layer, not a second
encoder pass. Column j of that table means label j, so the label list is sealed in and compared.

A token whose POS/FEATS are not what the morphologiser would have written was set by somebody else (a user
correcting it); that reading is then its only candidate.
"""
import json

import numpy as np

from sud_morph_pair import AGREE, FEATS, MorphPair, encode, pair_ids, pairs, token_values

F = len(FEATS)
OFF = -1e4


def _lse(x, axis):
    m = x.max(axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.exp(x - m).sum(axis=axis))


def _log_softmax(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def reading_values(label):
    d = dict(f.split("=", 1) for f in label.split("|") if "=" in f)
    return tuple([d.get("POS", "")] + [d.get(f, "") for f in FEATS[1:]])


class JointReading:
    def __init__(self, pair, readings, K=6, rounds=3, unary=0.5, scale=0.6, min_p=0.01):
        self.pair, self.readings = pair, list(readings)
        self.K, self.rounds, self.unary, self.scale, self.min_p = int(K), int(rounds), float(unary), float(scale), float(min_p)
        self.values = [reading_values(r) for r in self.readings]
        self.ids = encode([list(v) for v in self.values], pair.voc)

    @property
    def labels(self):
        return self.pair.labels

    def candidates(self, doc, morphologizer):
        """ids (n,K,F), logp (n,K) with OFF where unused, and label index (n,K), -1 = leave the token alone."""
        if list(morphologizer.labels) != self.readings:
            raise ValueError("joint reading model: the labels of the morphologizer are not the ones it was "
                             "trained on (or are in another order)")
        n = len(doc)
        now = [tuple(v) for v in token_values(doc)]
        if doc.tensor.shape[0] != n:                    # no encoder output: nothing to choose between
            return encode([list(v) for v in now], self.pair.voc)[:, None], np.zeros((n, 1), "float32"), np.full((n, 1), -1)
        sc = np.asarray(morphologizer.model.predict([doc])[0], dtype="float64")
        if len(sc) and abs(sc.sum(1) - 1).max() > 1e-3:
            sc = np.exp(sc - sc.max(1, keepdims=True))
            sc /= sc.sum(1, keepdims=True)
        idx = np.argsort(-sc, 1)[:, :self.K]
        lp = np.log(np.take_along_axis(sc, idx, 1) + 1e-12).astype("float32")
        keep = lp >= np.log(self.min_p)
        keep[:, 0] = True
        ids = self.ids[idx]
        for i, v in enumerate(now):
            if v != self.values[idx[i, 0]]:
                ids[i, 0] = encode([list(v)], self.pair.voc)[0]
                keep[i, 1:] = False
                idx[i, 0] = -1
        K = max(1, int(keep.sum(1).max())) if n else 1  # probabilities are sorted, so `keep` is a prefix
        return ids[:, :K], np.where(keep, lp, OFF).astype("float32")[:, :K], idx[:, :K]

    def decode(self, base, ids, lp, window, chunk=32768):
        """`base` (n+1, n, L) biaffine scores -> (n+1, n, L) log marginals (OFF outside the window) and
        the index of the chosen reading per token."""
        n, K = lp.shape
        L = base.shape[2]
        P, t, w = self.pair, self.pair.tables, self.pair.w
        h, d = pairs(n, window)
        geo = pair_ids(ids[:, 0], h, d)[:, -2:]         # distance, finite verbs between: from the top reading
        keep = lp > OFF
        kr = np.vstack([[True] + [False] * (K - 1), keep])
        pi, qd, qh = np.nonzero(keep[d][:, :, None] & kr[h][:, None])
        root = np.zeros((1, K, F), ids.dtype)
        hid = np.concatenate([root, ids])
        Dp = sum(t[c][ids[:, :, c]] for c in range(F))
        Hp = sum(t[F + c][hid[:, :, c]] for c in range(F))
        G = t[2 * F + len(AGREE)][geo[:, 0]] + t[2 * F + len(AGREE) + 1][geo[:, 1]]
        ag = list(AGREE)
        Z = np.empty((len(pi), L), "float32")
        for i in range(0, len(pi), chunk):
            p, a, b = pi[i:i + chunk], qd[i:i + chunk], qh[i:i + chunk]
            dd, hh = d[p], h[p]
            u, v = ids[dd, a][:, ag], hid[hh, b][:, ag]
            g = np.where((u <= 1) | (v <= 1), 0, np.where(u == v, 1, 2))
            x = Dp[dd, a] + Hp[hh, b] + G[p] + w["b1"]
            for j in range(len(ag)):
                x += t[2 * F + j][g[:, j]]
            x = np.maximum(x, 0) @ w["W2"].T + w["b2"]
            Z[i:i + chunk] = self.scale * (np.maximum(x, 0) @ w["W3"].T + w["b3"]) + base[hh, dd]
        hq, dq = h[pi], d[pi]
        A = np.full((n + 1, n, K, K), OFF, "float32")   # head, dep, dep reading, head reading
        A[hq, dq, qd, qh] = _lse(Z, 1)
        u0 = np.full((n + 1, K), OFF, "float32")
        u0[0, 0] = 0
        u0[1:] = lp
        u0 = _log_softmax(u0 * self.unary)
        own = np.zeros((n, K), "float32")               # arc choice of d -> reading of d
        dn = np.zeros((n + 1, n, K), "float32")         # arc choice of d -> reading of each possible head

        def messages():
            tot = u0 + dn.sum(1)
            tot[1:] += own
            return tot, _log_softmax(tot[:, None] - dn), _log_softmax(tot[1:] - own)

        for _ in range(self.rounds):
            _, mh, md = messages()
            Gm = _lse(A + md[None, :, :, None], 2)
            s = _lse(Gm + mh, 2)
            p = np.exp(_log_softmax(s.T).T)
            new_own = _lse(_lse(A + mh[:, :, None], 3), 0)
            dn = np.log(np.maximum(1 - p, 0)[..., None] + p[..., None] * np.exp(np.minimum(Gm - s[..., None], 20)) + 1e-9)
            dn[0] = 0
            own = new_own - _lse(new_own, 1)[:, None]
        tot, mh, md = messages()
        V = Z + (md[dq, qd] + mh[hq, dq, qh])[:, None]
        first = np.flatnonzero(np.r_[True, pi[1:] != pi[:-1]])      # nonzero() returns pi sorted
        mx = np.maximum.reduceat(V, first, 0)
        J = np.log(np.maximum(np.add.reduceat(np.exp(V - mx[pi]), first, 0), 1e-30)) + mx
        out = np.full((n + 1, n, L), OFF, "float32")
        out[h, d] = J
        full = _lse(_lse(out, 2), 0)
        out[h, d] -= full[d][:, None]
        return out, tot[1:].argmax(1)

    def to_disk(self, path):
        self.pair.to_disk(path)
        z = dict(np.load(path))
        z["joint"] = np.array(json.dumps(dict(K=self.K, rounds=self.rounds, unary=self.unary, scale=self.scale, min_p=self.min_p)))
        z["readings"] = np.array(self.readings, dtype=str)
        np.savez_compressed(path, **z)

    @classmethod
    def from_disk(cls, path):
        z = np.load(path)
        return cls(MorphPair.from_disk(path), [str(r) for r in z["readings"]], **json.loads(str(z["joint"])))
