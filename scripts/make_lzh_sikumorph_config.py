#!/usr/bin/env python3
"""Write lzh morphologiser configs whose encoder is the frozen SikuBERT STUDENT (the parser's `tok2vec`).

The shipped morphologiser (config_lzh_morph_adjfix_siku.cfg) is a standalone HashEmbedCNN(64) over a PCA'd 768->96
SikuBERT vector table. Here it LISTENS to the frozen 4L-312D student + hash CNN that the parser reads (408 wide),
so the transformer's contextual layers, not just a static row, reach the UPOS/FEATS decision.

    --variant listener      the student alone                              (is the encoder enough?)
    --variant listener_vec  student  +  the PCA'd static SikuBERT table (sud.StaticVecChannel, width 96)   (is it additive?)

Both keep the freeze recipe: the sourced `tok2vec`/`tagger`/`parser` are frozen, and `tok2vec` is in
`annotating_components` so the listener sees its output while training. Compare against
`training_lzh_morph_adjfix_siku_s{0,1,2}` (the 0.3.3 recipe) on pos_acc, morph_acc and the treebank-absent-character
slice (`report_lzh_sikuvec_adjfix.py`), three seeds, never the headline alone.
"""
import argparse

from thinc.api import Config

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="configs/config_lzh_morph_adjfix_siku.cfg")
ap.add_argument("--source", default="training_lzh_siku_final_h256_s0/model-best")
ap.add_argument("--variant", choices=("listener", "listener_vec"), required=True)
ap.add_argument("--width", type=int, default=408)   # 312 student + 96 hash CNN (the listener width; the static channel adds its own 96)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

cfg = Config().from_disk(a.base, interpolate=False)   # interpolate=False or E913
cfg["system"]["seed"] = a.seed
for comp in ("tok2vec", "tagger", "parser"):
    cfg["components"][comp] = {"source": a.source}
cfg["training"]["frozen_components"] = ["tok2vec", "tagger", "parser"]
cfg["training"]["annotating_components"] = ["tok2vec"]
listener = {"@architectures": "spacy.Tok2VecListener.v1", "width": a.width, "upstream": "tok2vec"}
cfg["components"]["morphologizer"]["model"]["tok2vec"] = (
    listener if a.variant == "listener"
    else {"@architectures": "sud.Tok2VecPlusFeats.v1", "tok2vec": listener,
          "feats_embed": {"@architectures": "sud.StaticVecChannel.v1", "width": 96}})
cfg.to_disk(a.out)
print(f"wrote {a.out}: {a.variant}, source={a.source}, seed={a.seed}")
