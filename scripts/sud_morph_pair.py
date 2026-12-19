"""Morphology-pair arc scorer: a small MLP over (dependent features, head features, agreement, distance)
whose label logits are ADDED to the biaffine's, scaled by a weight tuned on dev. numpy at inference;
`scripts/train_morph_pair.py` trains it (torch) and writes the .npz this reads.

WHY A SCORE AND NOT A FILTER (sa, 2026-12-20). The same model used to PRUNE candidate heads keeps 98.6 %
of gold heads while halving the candidates, and buys only ~0.2 LAS: the parser hardly ever chose the
heads it removes. Added as a score it is worth several times that, and a control that sees only UPOS and
distance recovers a fraction of it. See docs/sanskrit.md.

The decoder gives each dependent exactly one head, so adding unnormalised logits differs from adding
log-probabilities only by a constant per dependent, and no normalisation is needed.
"""
import numpy as np

FEATS = ("POS", "Case", "Number", "Gender", "Person", "VerbForm", "Mood", "Tense", "Voice", "Compound")
AGREE = (1, 2, 3, 4)            # indices into FEATS compared between head and dependent
EDGES = (1, 2, 3, 4, 5, 7, 11, 19)
N_DIST = 2 * len(EDGES) + 2
N_FIN = 4                       # finite verbs strictly between: 0, 1, 2+; 3 = head is the virtual root


def token_values(doc):
    """(n, len(FEATS)) value strings, '' where a feature is absent."""
    return [[t.pos_] + [",".join(t.morph.get(f)) for f in FEATS[1:]] for t in doc]


def build_vocab(rows):
    """One {value: id} per feature. 0 is reserved for out-of-vocabulary; '' always gets an id."""
    voc = [{"": 1} for _ in FEATS]
    for r in rows:
        for j, v in enumerate(r):
            voc[j].setdefault(v, len(voc[j]) + 1)
    return voc


def encode(rows, voc):
    # A column that was blank throughout training (the --control arm) stays blank: OOV would be a value
    # the network never met, and an OOV Mood would read as a finite verb.
    return np.array([[voc[j].get(v, 0) if len(voc[j]) > 1 else 1 for j, v in enumerate(r)] for r in rows],
                    dtype="int64").reshape(len(rows), len(FEATS))


def cardinalities(voc):
    one = [len(v) + 1 for v in voc]
    return one * 2 + [3] * len(AGREE) + [N_DIST, N_FIN]


def pairs(n, window):
    """(head, dep) index arrays, head 0 = virtual root: only the arcs the decoder may choose."""
    h, d = np.meshgrid(np.arange(n + 1), np.arange(n), indexing="ij")
    ok = (h == 0) | ((np.abs(h - 1 - d) <= window) & (h - 1 != d))
    return h[ok], d[ok]


def pair_ids(T, h, d):
    """(n_pairs, 2*len(FEATS) + len(AGREE) + 2) ids. `T` is encode()'s output."""
    H = np.vstack([np.zeros((1, T.shape[1]), T.dtype), T])
    a, b = T[d], H[h]
    cols = [a, b]
    for j in AGREE:             # 0 = either side silent, 1 = same, 2 = different ('' has id 1)
        x, y = a[:, j], b[:, j]
        cols.append(np.where((x <= 1) | (y <= 1), 0, np.where(x == y, 1, 2))[:, None])
    delta = h - 1 - d
    mag = np.abs(delta)
    dist = 2 * sum((mag >= e).astype("int64") for e in EDGES) - (delta < 0)
    dist = np.where(h == 0, 0, np.maximum(dist, 0) + 1)
    fin = np.concatenate([[0], np.cumsum(T[:, FEATS.index("Mood")] != 1)])
    lo, hi = np.minimum(h - 1, d) + 1, np.maximum(h - 1, d)
    between = np.where(h == 0, 3, np.clip(fin[np.maximum(hi, 0)] - fin[np.minimum(lo, len(T))], 0, 2))
    return np.concatenate(cols + [dist[:, None], between[:, None]], axis=1)


class MorphPair:
    """Loaded weights. `tables[c]` is feature column c's embedding already multiplied through the first
    layer, so that layer is a sum of table rows rather than a matrix product over every pair."""

    def __init__(self, voc, labels, weights, scale=0.0):
        self.voc, self.labels, self.scale = voc, list(labels), float(scale)
        self.w = {k: np.asarray(v, dtype="float32") for k, v in weights.items()}
        off = np.concatenate([[0], np.cumsum(cardinalities(voc))])
        dim = self.w["E"].shape[1]
        if off[-1] != len(self.w["E"]):
            raise ValueError("morph_pair: embedding rows do not match the vocabulary")
        self.tables = [self.w["E"][off[c]:off[c + 1]] @ self.w["W1"][:, c * dim:(c + 1) * dim].T
                       for c in range(len(off) - 1)]

    def logits(self, doc, window, chunk=65536):
        """(n+1, n, n_labels); zero outside the window, which the decoder masks anyway."""
        n = len(doc)
        T = encode(token_values(doc), self.voc)
        h, d = pairs(n, window)
        out = np.zeros((n + 1, n, len(self.labels)), dtype="float32")
        w = self.w
        for i in range(0, len(h), chunk):
            hh, dd = h[i:i + chunk], d[i:i + chunk]
            ids = pair_ids(T, hh, dd)
            x = w["b1"] + sum(t[ids[:, c]] for c, t in enumerate(self.tables))
            x = np.maximum(x, 0) @ w["W2"].T + w["b2"]
            out[hh, dd] = np.maximum(x, 0) @ w["W3"].T + w["b3"]
        return out

    def to_disk(self, path):
        np.savez_compressed(path, scale=self.scale, labels=np.array(self.labels, dtype=str),
                            **{f"voc_{j}": np.array(sorted(v, key=v.get), dtype=str)
                               for j, v in enumerate(self.voc)},
                            **{f"w_{k}": v for k, v in self.w.items()})

    @classmethod
    def from_disk(cls, path):
        z = np.load(path)
        voc = [{str(s): i + 1 for i, s in enumerate(z[f"voc_{j}"])} for j in range(len(FEATS))]
        return cls(voc, [str(x) for x in z["labels"]],
                   {k[2:]: z[k] for k in z.files if k.startswith("w_")}, float(z["scale"]))
