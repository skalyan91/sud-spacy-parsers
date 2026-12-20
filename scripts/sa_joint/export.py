"""torch joint model + the morphologiser label list -> the .npz that sud_joint_reading reads.
    export.py NET.pt PIPELINE PARSER_CHECKPOINT OUT.npz --unary U --scale B   (U and B from score.py, tuned on dev)"""
import argparse, sys
import torch
sys.path.insert(0, "scripts")
import seg_code, spacy                                  # noqa
from sud_joint_reading import JointReading, LabelEvidence, dep_class
from sud_morph_pair import MorphPair
a = argparse.ArgumentParser(); a.add_argument("net"); a.add_argument("pipeline"); a.add_argument("labels_from"); a.add_argument("out")
a.add_argument("--unary", type=float, required=True); a.add_argument("--scale", type=float, required=True); a.add_argument("--rounds", type=int, default=3); a.add_argument("--K", type=int, default=6)
a.add_argument("--evidence", default="", help="TRAIN .spacy to count verb evidence from"); a.add_argument("--evidence-weight", type=float, default=0.5); a.add_argument("--shrink", type=float, default=5.0)
a.add_argument("--readings", default="", help="tagger.py net whose label list to use instead of the morphologizer of PIPELINE")
a = a.parse_args()
import json
labels = json.load(open(a.labels_from + "/meta.json"))["labels"]
z = torch.load(a.net, weights_only=False); sd = {k: v.numpy() for k, v in z["sd"].items()}
w = dict(E=sd["emb.weight"], W1=sd["w1.weight"], b1=sd["w1.bias"], W2=sd["f2.weight"], b2=sd["f2.bias"], W3=sd["f3.weight"], b3=sd["f3.bias"])
assert len(labels) == len(w["b3"])
if a.readings:
    sys.path.insert(0, "scripts/sa_joint")
    from newtag import spell
    readings = [spell(l) for l in torch.load(a.readings, map_location="cpu", weights_only=False)["labs"]]
else:
    readings = spacy.load(a.pipeline).get_pipe("morphologizer").labels
ev = None
if a.evidence:
    from collections import Counter, defaultdict
    from spacy.tokens import DocBin
    li = {l: i for i, l in enumerate(labels)}; H = defaultdict(Counter); B = defaultdict(Counter)
    for d in DocBin().from_disk(a.evidence).get_docs(spacy.blank("xx").vocab):
        for t in d:
            if t.head.i != t.i and t.head.pos_ in ("VERB", "ADJ", "NOUN"):
                k = dep_class(t.pos_, ",".join(t.morph.get("Case"))); j = li.get(t.dep_, -1)
                # NOMINALS ONLY. Counting clauses, particles and auxiliaries too is worth +0.05 LAS and costs parataxis
                # F 25.4 -> 20.9 and comp:aux 55.9 -> 37.1 (dev): iti goes to comp:obj under any verb of saying.
                if not k.startswith("N|"): continue
                B[k][j] += 1; H[t.head.lemma_ + "\t" + k][j] += 1
    ev = LabelEvidence({k: dict(c) for k, c in H.items()}, {k: dict(c) for k, c in B.items()}, len(labels), a.evidence_weight, a.shrink)
    print("evidence for", len(H), "lemma x case pairs")
JointReading(MorphPair(z["voc"], labels, w, 1.0), readings, a.K, a.rounds, a.unary, a.scale, evidence=ev).to_disk(a.out)
print("wrote", a.out)
