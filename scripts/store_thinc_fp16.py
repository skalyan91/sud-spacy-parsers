#!/usr/bin/env python
"""Re-store the float32 thinc weights of a model directory as float16 (the container read by
`sud_tinybert_infer.unpack_thinc_fp16`) and wire `[nlp] after_pipeline_creation` to the loader that upcasts them.

    store_thinc_fp16.py MODEL_DIR [--components parser,morphologizer,...]

Compute stays float32; only the file shrinks. The component list defaults to every directory with a `model` file that is
a thinc model. Prints, per component, the bytes before/after and the largest rounding error. Idempotent: a component whose
file is already a container is skipped.
"""
import argparse
import pathlib
import sys

import numpy
import srsly
from thinc.api import Config

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sud_tinybert_infer import _array_leaves, pack_thinc_fp16, unpack_thinc_fp16  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("--components", default="")
args = ap.parse_args()
root = pathlib.Path(args.model_dir)
cfg = Config().from_disk(root / "config.cfg", interpolate=False)
names = [c for c in args.components.split(",") if c] or [
    n for n in cfg["nlp"]["pipeline"] if (root / n / "model").is_file()]
done = []
for n in names:
    f = root / n / "model"
    raw = f.read_bytes()
    if b"sud_storage" in raw[:64]:
        print(f"{n:14s} already fp16 container, skipped")
        done.append(n)
        continue
    packed = pack_thinc_fp16(raw)
    back = srsly.msgpack_loads(unpack_thinc_fp16(packed, n))
    orig = srsly.msgpack_loads(raw)
    err = max((float(numpy.abs(a.astype(numpy.float64) - b.astype(numpy.float64)).max())
               for (_, a), (_, b) in zip(_array_leaves(orig), _array_leaves(back)) if a.size), default=0.0)
    f.write_bytes(packed)
    done.append(n)
    print(f"{n:14s} {len(raw)/2**20:6.2f} -> {len(packed)/2**20:6.2f} MB   max |rounding error| {err:.2e}")
if done:
    cfg["nlp"]["after_pipeline_creation"] = {"@callbacks": "sud.fp16_thinc_storage.v1"}
    cfg.to_disk(root / "config.cfg")
