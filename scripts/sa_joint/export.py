"""torch joint model + the morphologiser label list -> the .npz that sud_joint_reading reads.
    export.py NET.pt PIPELINE PARSER_CHECKPOINT OUT.npz --unary U --scale B   (U and B from score.py, tuned on dev)"""
import argparse, sys
import torch
sys.path.insert(0, "scripts")
import seg_code, spacy                                  # noqa
from sud_joint_reading import JointReading
from sud_morph_pair import MorphPair
a = argparse.ArgumentParser(); a.add_argument("net"); a.add_argument("pipeline"); a.add_argument("labels_from"); a.add_argument("out")
a.add_argument("--unary", type=float, required=True); a.add_argument("--scale", type=float, required=True); a.add_argument("--rounds", type=int, default=3); a.add_argument("--K", type=int, default=6)
a = a.parse_args()
import json
labels = json.load(open(a.labels_from + "/meta.json"))["labels"]
z = torch.load(a.net, weights_only=False); sd = {k: v.numpy() for k, v in z["sd"].items()}
w = dict(E=sd["emb.weight"], W1=sd["w1.weight"], b1=sd["w1.bias"], W2=sd["f2.weight"], b2=sd["f2.bias"], W3=sd["f3.weight"], b3=sd["f3.bias"])
assert len(labels) == len(w["b3"])
mo = spacy.load(a.pipeline).get_pipe("morphologizer")
JointReading(MorphPair(z["voc"], labels, w, 1.0), mo.labels, a.K, a.rounds, a.unary, a.scale).to_disk(a.out)
print("wrote", a.out)
