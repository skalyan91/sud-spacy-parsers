#!/usr/bin/env python
"""Exit 0 iff two model directories carry the same `sud.TinyBertPlusHash.v1` tok2vec, compared by VALUE.

    cmp_torch_tok2vec.py MODEL_A MODEL_B

`cmp` on `tok2vec/model` is the freeze recipe's check, and it cannot be used for a torch encoder: the file is a
torch pickle, and re-saving an unchanged module changes a few bytes of container metadata (12 bytes, measured on
the bert-ko-small chain) while every tensor stays equal. So: every BERT tensor, the layer mix and gamma must be
torch.equal, and the hash-embed CNN branch (msgpack, deterministic) must match byte for byte.
"""
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_code  # noqa: F401,E402
import spacy  # noqa: E402
import torch  # noqa: E402


def load(path):
    m = spacy.load(path).get_pipe("tok2vec").model
    sd = {k: v.detach().clone() for k, v in m.layers[0].layers[0].shims[0]._model.state_dict().items()}
    return sd, m.layers[1].to_bytes()


(a, ca), (b, cb) = load(sys.argv[1]), load(sys.argv[2])
ok = set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a) and ca == cb
print(f"    {len(a)} tensors equal: {set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)}; CNN branch bytes equal: {ca == cb}")
sys.exit(0 if ok else 1)
