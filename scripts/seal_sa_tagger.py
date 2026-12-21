"""seal_sa_tagger.py TAGGER.pt CLAUSE.pt OUTDIR [--fp32] [--check N]

Convert the torch sa tagger (scripts/sa_joint/tagger.py) and clause-boundary classifier (scripts/sa_joint/cbclf.py) into the
numpy components of scripts/sa_tagger.py: OUTDIR/sa_tagger and OUTDIR/sa_clause_bounds, each a weights.npz + meta.json that
the component's from_disk reads. The DCS output layers of the tagger are dropped (the runtime reads the treebank head).

Refuses unless the twin agrees with torch on the first N dev sentences (default 300), run with their marks: the arg-max
reading and lemma script on every token (float32), and on >= 99.9 % of tokens with float16 storage, and the boundary
probabilities to within 1e-4 (float32) / 2e-2 (float16)."""
import argparse
import pickle
import json
import pathlib
import sys

sys.path[:0] = ["scripts", "scripts/sa_joint"]
import numpy as np  # noqa: E402
import torch  # noqa: E402

import sa_tagger as S  # noqa: E402


def tagger_weights(z):
    sd = {k: v.float().numpy() for k, v in z["sd"].items()}
    W = {k: v for k, v in sd.items() if not k.endswith((".1.weight", ".1.bias")) or not k.startswith(("fv.", "own.", "lem."))}
    meta = dict(kind="sa_tagger", labs=z["labs"], scr=[list(s) for s in z["scr"]], chars=z["chars"], cfg=z["cfg"],
                source="scripts/sa_joint/tagger.py", dev=json.loads(json.dumps(z.get("dev", {}), default=float)))
    return W, meta


def clause_weights(z):
    W = {k: v.float().numpy() for k, v in z["sd"].items()}
    return W, dict(kind="sa_clause_bounds", RV=z["RV"], H=z["H"], source="scripts/sa_joint/cbclf.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tagger"); ap.add_argument("clause"); ap.add_argument("out")
    ap.add_argument("--fp32", action="store_true"); ap.add_argument("--check", type=int, default=300)
    ap.add_argument("--data", default="/private/tmp/claude-501/s/011787564432/scratchpad/joint/tag.pkl", help="tagdata.py output: dev sentences with marks")
    a = ap.parse_args()
    import tagger as G
    import cbmodel
    import newtag as N
    zt = torch.load(a.tagger, map_location="cpu", weights_only=False); zc = torch.load(a.clause, map_location="cpu", weights_only=False)
    out = pathlib.Path(a.out)
    Wt, mt = tagger_weights(zt); Wc, mc = clause_weights(zc)
    mt["fp16"] = mc["fp16"] = not a.fp32
    S._save(out / "sa_tagger", Wt, mt, not a.fp32); S._save(out / "sa_clause_bounds", Wc, mc, not a.fp32)
    tw, tm = S._load(out / "sa_tagger", "check"); cw, cm = S._load(out / "sa_clause_bounds", "check")
    tn, cn = S.TaggerNet(tw, tm), S.ClauseNet(cw, cm)
    T = N.Tagger(a.tagger); net, RV = cbmodel.load(a.clause)
    if not pathlib.Path(a.data).exists():
        raise SystemExit(f"no dev sentences to check against ({a.data})")
    D = pickle.load(open(a.data, "rb"))["dev"][:a.check]
    n = same_r = same_l = 0; cb = 0.0
    for s in D:
        p0, q0 = T.probs(s["form"], s["norm"], s["cpd"], s["marks"]); p1, q1 = tn(s["form"], s["norm"], s["cpd"], s["marks"])
        n += len(p0); same_r += int((p0.argmax(1) == p1.argmax(1)).sum()); same_l += int((q0.argmax(1) == q1.argmax(1)).sum())
        if len(s["form"]) > 1:
            read = [T.labs[i] for i in p0.argmax(1)]; lem = [G.apply_script(x, T.scr[j]) or x for x, j in zip(s["norm"], q0.argmax(1))]
            c0 = cbmodel.predict(net, RV, s["norm"], lem, read, s["cpd"], s["marks"]); c1 = cn(s["norm"], lem, read, s["cpd"], s["marks"])
            cb = max(cb, float(np.abs(c0 - c1).max()))
    r, l = same_r / n, same_l / n
    print(f"tokens {n}: same reading {100 * r:.3f} %, same lemma script {100 * l:.3f} %, boundary max |diff| {cb:.2e} "
          f"({'float16' if not a.fp32 else 'float32'} storage)")
    floor, tol = (1.0, 1e-4) if a.fp32 else (0.999, 2e-2)
    if r < floor or l < floor or cb > tol:
        raise SystemExit("REFUSED: the numpy twin does not match the torch nets")
    print("sealed:", out / "sa_tagger", out / "sa_clause_bounds")


if __name__ == "__main__":
    main()
