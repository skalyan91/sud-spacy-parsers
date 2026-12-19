#!/usr/bin/env python
"""Train the morphology-pair arc scorer (`sud_morph_pair.py`) for an arc-factored checkpoint.

Two steps, so one scorer can be paired with several parser seeds:
    train_morph_pair.py fit  --lang sa --like CKPT --out mp.npz [--seed N] [--control]
    train_morph_pair.py tune --lang sa --ckpt CKPT --scorer mp.npz --out mp_tuned.npz
`fit` trains on PREDICTED morphology from the same upstream chain the parser reads. `tune` picks the scale
on DEV and reports test once at that scale. --control blanks every feature but UPOS: whatever it gains is
ensembling, not morphology.
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_code  # noqa: E402,F401
import spacy  # noqa: E402
import json  # noqa: E402
import sud_morph_pair as mp  # noqa: E402
import sud_arcfactored_parser as ap_  # noqa: E402
import train_arcfactored as tr  # noqa: E402

SCALES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0)


def annotated(nlp, cfg, lang, split, upstream):
    gold = tr.explode_sentences(tr.load(lang, split, nlp))
    inputs = cfg.get("tokeniser_inputs", ())
    tr.check_inputs(gold, inputs, split)
    return gold, tr.make_plain(nlp, gold, upstream, inputs)


def targets(d, li):
    return (np.array([0 if t.head.i == t.i else t.head.i + 1 for t in d]),
            np.array([li.get(t.dep_, -1) for t in d]))


def fit(a):
    import torch
    import torch.nn as nn
    torch.manual_seed(a.seed)
    cfg = tr.LANGS[a.lang]
    meta = json.loads((pathlib.Path(a.like) / "meta.json").read_text())
    labels, window = meta["labels"], meta["window"]
    li = {l: i for i, l in enumerate(labels)}
    nlp = spacy.load(meta["src"])
    gold, plain = annotated(nlp, cfg, a.lang, "train", meta["upstream"])
    rows = [mp.token_values(d) for d in plain]
    if a.control:
        rows = [[[r[0]] + [""] * (len(mp.FEATS) - 1) for r in s] for s in rows]
    voc = mp.build_vocab(r for s in rows for r in s)
    items = [(mp.encode(s, voc), *targets(g, li)) for s, g in zip(rows, gold) if 1 < len(g) <= a.max_len]
    card = mp.cardinalities(voc)
    off = torch.tensor(np.concatenate([[0], np.cumsum(card)[:-1]]))
    emb = nn.Embedding(sum(card), a.dim)
    f1, f2, f3 = nn.Linear(a.dim * len(card), 192), nn.Linear(192, 128), nn.Linear(128, len(labels))
    net = nn.ModuleList([emb, f1, f2, f3])
    drop = nn.Dropout(0.1)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    steps = a.epochs * (len(items) // a.batch + 1)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    rng = np.random.default_rng(a.seed)
    for ep in range(a.epochs):
        order, tot, cnt = rng.permutation(len(items)), 0.0, 0
        for i in range(0, len(order), a.batch):
            batch = [items[j] for j in order[i:i + a.batch]]
            hd = [mp.pairs(len(T), window) for T, _, _ in batch]
            ids = torch.tensor(np.concatenate([mp.pair_ids(T, h, d) for (T, _, _), (h, d) in zip(batch, hd)]))
            z = f3(torch.relu(f2(drop(torch.relu(f1(emb(ids + off).flatten(1)))))))
            loss, p, toks = 0.0, 0, 0
            for (T, gh, gl), (h, d) in zip(batch, hd):
                n = len(T)
                q = torch.full((n, n + 1, len(labels)), -1e4)
                q[torch.tensor(d), torch.tensor(h)] = z[p:p + len(h)]
                p += len(h)
                lp = torch.log_softmax(q.reshape(n, -1), -1)
                loss = loss - lp[torch.arange(n), torch.tensor(gh * len(labels) + gl)].sum()
                toks += n
            opt.zero_grad()
            (loss / toks).backward()
            opt.step()
            sch.step()
            tot += float(loss.detach())
            cnt += toks
        print(f"  epoch {ep}: loss {tot / cnt:.4f}", flush=True)
    w = {"E": emb.weight, "W1": f1.weight, "b1": f1.bias, "W2": f2.weight, "b2": f2.bias,
         "W3": f3.weight, "b3": f3.bias}
    m = mp.MorphPair(voc, labels, {k: v.detach().numpy() for k, v in w.items()})
    # The runtime twin must match the trained network, or everything downstream measures the twin.
    T, _, _ = items[0]
    d0 = next(p_ for p_, g in zip(plain, gold) if 1 < len(g) <= a.max_len)
    h, d = mp.pairs(len(T), window)
    with torch.no_grad():
        want = f3(torch.relu(f2(torch.relu(f1(emb(torch.tensor(mp.pair_ids(T, h, d)) + off).flatten(1)))))).numpy()
    if not a.control and np.abs(m.logits(d0, window)[h, d] - want).max() > 1e-3:
        raise SystemExit("numpy twin disagrees with the trained torch network")
    m.to_disk(a.out)
    print(f"  saved -> {a.out}", flush=True)


def load_parser(nlp, ckpt):
    P = ap_.ArcFactoredParser(nlp.vocab)
    P.from_disk(ckpt)
    if P.meta.get("lemvec") and P._lemvec_idx is None:
        idx, V = tr.load_lemvec_table(P.meta["lemvec_table"])
        P._lemvec_idx, P._lemvec_V = idx, V.astype("float32")
    return P


def las(P, gold, plain, X):
    u = l = n = 0
    for g, d, x in zip(gold, plain, X):
        heads, labs, _ = P._decode(x, d)
        for i, t in enumerate(g):
            n += 1
            if heads[i] == (0 if t.head.i == t.i else t.head.i + 1):
                u += 1
                l += labs[i] == t.dep_
    return 100 * u / n, 100 * l / n


def tune(a):
    cfg = tr.LANGS[a.lang]
    meta = json.loads((pathlib.Path(a.ckpt) / "meta.json").read_text())
    nlp = spacy.load(meta["src"])
    P = load_parser(nlp, a.ckpt)
    P.morph_pair = mp.MorphPair.from_disk(a.scorer)
    if P.morph_pair.labels != P.meta["labels"]:
        raise SystemExit("scorer and checkpoint disagree on label order")
    data = {}
    for sp in ("dev", "test"):
        g, p = annotated(nlp, cfg, a.lang, sp, meta["upstream"])
        data[sp] = (g, p, [P.encoder.predict([d])[0] for d in p])
    best = (-1.0, 0.0)
    for s in SCALES:
        P.morph_pair.scale = s
        r = las(P, *data["dev"])
        if r[1] > best[0]:
            best = (r[1], s)
    out = {"ckpt": a.ckpt, "scorer": a.scorer, "scale": best[1], "dev_las": best[0]}
    for name, s in (("base", 0.0), ("with_scorer", best[1])):
        P.morph_pair.scale = s
        out[f"test_{name}"] = las(P, *data["test"])
    print("  " + json.dumps(out), flush=True)
    if a.out:
        P.morph_pair.scale = best[1]
        P.morph_pair.to_disk(a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--like", required=True, help="a checkpoint: labels, window and upstream come from it")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--epochs", type=int, default=6)
    f.add_argument("--batch", type=int, default=32)
    f.add_argument("--dim", type=int, default=24)
    f.add_argument("--max-len", type=int, default=60)
    f.add_argument("--control", action="store_true")
    t = sub.add_parser("tune")
    t.add_argument("--ckpt", required=True)
    t.add_argument("--scorer", required=True)
    for p in (f, t):
        p.add_argument("--lang", required=True)
        p.add_argument("--out", default="", required=p is f)
    a = ap.parse_args()
    (fit if a.cmd == "fit" else tune)(a)


if __name__ == "__main__":
    main()
