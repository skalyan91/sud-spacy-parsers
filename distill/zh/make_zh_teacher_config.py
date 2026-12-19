#!/usr/bin/env python
"""Derive the zh TEACHER (and a pod-safe STUDENT) config from the shipped student arm's config.

The teacher is the SAME recipe as the shipped zh 0.3.0 parser arm (`sud.TinyBertPlusHash.v1`, learned layer
mix, hash CNN, transition parser, hidden width 256, simplified-character map) with the 6L-288D minirbt swapped
for a full hfl RoBERTa-wwm-ext. It is never shipped; its job is to measure headroom and label silver text.

    python distill/zh/make_zh_teacher_config.py ft|frozen OUT.cfg [--encoder base|large]
    python distill/zh/make_zh_teacher_config.py student OUT.cfg

Run from the repo root. Differences from configs/config_zh_bert_t2s_h256.cfg, and nothing else:
  * tok2vec model_path / freeze / listener widths (teacher), warmup_linear 1000/20000 @1e-4 (ft mode, as lzh);
  * train/dev paths are filled in (the shipped config leaves them null; the CLI fills them);
  * [nlp.tokenizer] is the CHAR segmenter and [initialize.tokenizer] is emptied. The shipped training config
    pointed at pkuseg files (models/zh_gsdsimp_pkuseg, corpus_zh_pkuseg_simp/userdict.txt) that a pod does not
    have. sud.GoldTokCorpus.v1 hands the parser gold words, so the tokenizer never runs in training or in
    score_bare_zh.py / teacher_label_zh.py. `student` applies ONLY this tokenizer change, so teacher, students
    and the labelling step share one tokenizer setting.
The char_map (models/t2s_charmap.json) is kept: the encoder must keep reading SIMPLIFIED forms (minirbt on
traditional text lost 0.9 LAS; with the map it gained 1.7). RoBERTa-wwm-ext shares minirbt's 21 128-piece vocab.
"""
import argparse
from thinc.api import Config

ENC = {"base": ("models/chinese_roberta_wwm_ext", 768), "large": ("models/chinese_roberta_wwm_ext_large", 1024)}
CORP = "corpus_zh_trad/zh_gsd-sud-%s.relabeled_ext.spacy"

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["ft", "frozen", "student"])
ap.add_argument("out")
ap.add_argument("--encoder", choices=list(ENC), default="base")
ap.add_argument("--train", default=CORP % "train")
ap.add_argument("--dev", default=CORP % "dev")
a = ap.parse_args()

cfg = Config().from_disk("configs/config_zh_bert_t2s_h256.cfg", interpolate=False)
cfg["nlp"]["tokenizer"] = {"@tokenizers": "spacy.zh.ChineseTokenizer", "segmenter": "char"}
cfg["initialize"]["tokenizer"] = {}   # spaCy requires the section; empty = char segmenter, no files
cfg["paths"]["train"], cfg["paths"]["dev"] = a.train, a.dev
if a.mode != "student":
    path, hidden = ENC[a.encoder]
    t = cfg["components"]["tok2vec"]["model"]
    t["model_path"] = path
    t["freeze"] = a.mode == "frozen"
    for comp in ("tagger", "parser"):
        cfg["components"][comp]["model"]["tok2vec"]["width"] = hidden + 96   # BERT hidden + hash CNN (96)
    if a.mode == "ft":   # an updated pretrained encoder wants a small, warmed-up rate
        cfg["training"]["optimizer"]["learn_rate"] = {"@schedules": "warmup_linear.v1", "warmup_steps": 1000,
                                                      "total_steps": 20000, "initial_rate": 1e-4}
cfg.to_disk(a.out)
print(a.out, a.mode, a.encoder if a.mode != "student" else "")
