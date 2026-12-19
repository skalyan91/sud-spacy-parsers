#!/usr/bin/env python
"""Derive the lzh TEACHER configs from the shipped student arm's config.

The teacher is the SAME recipe as the shipped arm (`sud.TinyBertPlusHash.v1`, learned layer mix, hash CNN,
transition parser, hidden width 256, rewritten corpus) with the 4L-312D student swapped for the full
12L-768D SIKU-BERT it was distilled from. It is never shipped (torch + 400 MB); its job is to measure the
headroom a better encoder offers and, if there is any, to label text for the student.

    make_lzh_teacher_config.py frozen|ft OUT.cfg
"""
import sys
from thinc.api import Config

mode, out = sys.argv[1], sys.argv[2]
cfg = Config().from_disk("configs/config_lzh_siku_final_h256.cfg", interpolate=False)
t = cfg["components"]["tok2vec"]["model"]
t["model_path"] = "models/sikubert_full"
t["freeze"] = mode == "frozen"
for comp in ("tagger", "parser"):
    cfg["components"][comp]["model"]["tok2vec"]["width"] = 768 + 96
cfg["paths"]["train"] = "corpus_lzh_trad_pf/lzh_kyoto-sud-train.relabeled_ext.udep_ruled.punct.rulemerged.spacy"
cfg["paths"]["dev"] = "corpus_lzh_trad_pf/lzh_kyoto-sud-dev.relabeled_ext.udep_ruled.punct.rulemerged.spacy"
if mode == "ft":   # a pretrained encoder being updated wants a small, warmed-up rate (scripts/make_tinybert_config.py)
    cfg["training"]["optimizer"]["learn_rate"] = {"@schedules": "warmup_linear.v1", "warmup_steps": 1000,
                                                  "total_steps": 20000, "initial_rate": 1e-4}
cfg.to_disk(out)
print(out, mode)
