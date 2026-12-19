#!/usr/bin/env python
"""Derive the ko TEACHER config from the shipped student arm's config (run from the repo root).

    .venv/bin/python distill/ko/make_ko_teacher_config.py [OUT.cfg] [--model-path models/klue_bert_base]

The teacher is the SAME recipe as the student arm (configs/config_ko_analyser_bert_h256.cfg): single-sentence
gold_preproc reader, `sud.TinyBertPlusHash.v1` with a learned layer mix, the hash CNN carrying
`sud.KoAnalyserEmbed.v1` (mecab-ko first/last morpheme + tagset multi-hot), tagger + transition parser with
hidden width 256. ONLY three things change, so a headroom gap can be attributed to the encoder:
  * the encoder: frozen lassl/bert-ko-small (12L-256D, vocab 51 200) -> FINE-TUNED klue/bert-base (12L-768D, vocab 32 000);
  * the listener width: 256 + 96 -> 768 + 96 (tagger and parser);
  * the optimiser: a fine-tuned encoder wants a warmed-up small rate (warmup_linear 1000 / 20000 steps, 1e-4),
    as scripts/make_lzh_teacher_config.py ft mode.
The analyser channel is deliberately KEPT: the student reads it, so a teacher without it would be compared
against the student on a different input and its gap would be mis-attributed (part of it would be the
channel, which is worth +16.85 LAS on its own, docs/korean.md).
Paths are pinned to the shipped corpus (corpus_ko_eojeol, relabeled_ext), the one the student trained on.
"""
import sys
from pathlib import Path

from thinc.api import Config

args = [a for a in sys.argv[1:] if not a.startswith("--")]
out = args[0] if args else "distill/ko/config_ko_teacher_ft.cfg"
model_path = "models/klue_bert_base"
if "--model-path" in sys.argv:
    model_path = sys.argv[sys.argv.index("--model-path") + 1]

cfg = Config().from_disk("configs/config_ko_analyser_bert_h256.cfg", interpolate=False)   # interpolate=False: E913
t = cfg["components"]["tok2vec"]["model"]
assert t["@architectures"] == "sud.TinyBertPlusHash.v1"
t["model_path"] = model_path
t["freeze"] = False
t["mix"] = True
t["width"] = 0                      # keep the encoder's own 768
t["max_len"] = 256
for comp in ("tagger", "parser"):
    cfg["components"][comp]["model"]["tok2vec"]["width"] = 768 + 96
cfg["paths"]["train"] = "corpus_ko_eojeol/ko_gsd-sud-train.relabeled_ext.spacy"
cfg["paths"]["dev"] = "corpus_ko_eojeol/ko_gsd-sud-dev.relabeled_ext.spacy"
cfg["training"]["max_steps"] = 20000
cfg["training"]["patience"] = 5000
cfg["training"]["optimizer"]["learn_rate"] = {"@schedules": "warmup_linear.v1", "warmup_steps": 1000,
                                              "total_steps": 20000, "initial_rate": 1e-4}
Path(out).parent.mkdir(parents=True, exist_ok=True)
cfg.to_disk(out)
print(out, "teacher ft", model_path)
