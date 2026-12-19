#!/usr/bin/env python
"""Derive the en STUDENT and TEACHER configs (run from the repo root).

    .venv/bin/python distill/en/make_en_teacher_config.py            # writes all four configs below
    .venv/bin/python distill/en/make_en_teacher_config.py teacher-ft OUT.cfg [--model-path models/bert_base_uncased] [--hidden 768]

Writes:
  config_en_student.cfg            configs/config_en_gum_tinybert_hash_frozen_mix_h256.cfg with the paths pointed at the
                                   vnrulings7 corpus and total_steps made explicit (40000; run_en_distill.sh overrides it too)
  config_en_teacher_ft.cfg         bert-base-uncased (12L-768D, 30 522 pieces, Apache-2.0), FINE-TUNED, same hash CNN beside it
  config_en_teacher_frozen.cfg     the same encoder frozen (learned layer mix only), as lzh's `frozen` mode
  config_en_teacher_large_ft.cfg   bert-large-uncased (24L-1024D, same vocab), fine-tuned; the fallback if base fails the gate

The teacher is the SAME recipe as the student (sud.TinyBertPlusHash.v1: layer-mixed BERT + hash CNN over NORM/PREFIX/SUFFIX/SHAPE,
tagger, TransitionBasedParser.v2 hidden 256): only the encoder, the listener width (hidden + 96) and the optimiser change, so
a teacher-minus-student gap is the encoder's. CASE: both encoders are UNCASED and both keep the hash CNN, whose SHAPE/NORM/PREFIX
attributes see capitalisation, so the teacher sees what the student sees. Any bert-*-uncased checkpoint needs no encoder code
change: `_BertMix` loads `BertModel` and the HF fast tokenizer lower-cases and strips accents itself.

roberta-large / deberta-v3-large are NOT written because they need a NEW encoder (not this file): `BertModel.from_pretrained` on a
RoBERTa checkpoint loads without error and is wrong (position ids offset by padding_idx+1, no token types, byte-level BPE with
a leading-space convention: `is_split_into_words` needs add_prefix_space=True). distill/la/la_teacher_code.py already registers
`sud.AutoTransformerPlusHash.v1` (AutoModel/AutoConfig) for that; reuse it with add_prefix_space for English. DeBERTa-v3 would
additionally need relative-position attention in fp32 and a SentencePiece tokenizer, and its fast tokenizer's word_ids are less
reliable. Not recommended until bert-large has been tried.
"""
import sys
from pathlib import Path

from thinc.api import Config

BASE = "configs/config_en_gum_tinybert_hash_frozen_mix_h256.cfg"
P = "corpus_en_gum_vnrulings7/en_ewtgum-sud-{}.relabeled_ext.udep_resolved.agreefix.spacy"
STEPS = 40000


def student():
    cfg = Config().from_disk(BASE, interpolate=False)       # interpolate=False: E913
    cfg["paths"]["train"], cfg["paths"]["dev"] = P.format("train"), P.format("dev")
    cfg["training"]["max_steps"] = STEPS
    cfg["training"]["patience"] = 8000
    # warmup_linear reaches EXACTLY 0 at total_steps (lzh/ko lesson): the horizon must be the real budget
    cfg["training"]["optimizer"]["learn_rate"]["total_steps"] = STEPS
    # select model-best on dev LAS alone (the shipped selector is tag 0.5 + UAS/LAS 0.25 each; silver TAG is teacher-made and
    # the parser arm's tagger is discarded at packaging, so tag accuracy must not pick the checkpoint)
    sw = cfg["training"]["score_weights"]
    sw["tag_acc"], sw["dep_uas"], sw["dep_las"] = 0.0, 0.0, 1.0
    return cfg


def teacher(model_path, hidden, frozen):
    cfg = student()
    t = cfg["components"]["tok2vec"]["model"]
    assert t["@architectures"] == "sud.TinyBertPlusHash.v1"
    t["model_path"], t["freeze"], t["mix"], t["width"], t["max_len"] = model_path, frozen, True, 0, 256
    for comp in ("tagger", "parser"):
        cfg["components"][comp]["model"]["tok2vec"]["width"] = hidden + 96
    cfg["training"]["max_steps"], cfg["training"]["patience"] = 20000, 5000
    cfg["training"]["eval_frequency"] = 500
    if not frozen:    # a pretrained encoder being updated wants a small warmed-up rate (as make_lzh_teacher_config.py ft)
        cfg["training"]["optimizer"]["learn_rate"] = {"@schedules": "warmup_linear.v1", "warmup_steps": 1000,
                                                      "total_steps": 20000, "initial_rate": 1e-4}
    else:
        cfg["training"]["optimizer"]["learn_rate"]["total_steps"] = 20000
    return cfg


def main():
    here = Path(__file__).resolve().parent
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    mp = sys.argv[sys.argv.index("--model-path") + 1] if "--model-path" in sys.argv else None
    hd = int(sys.argv[sys.argv.index("--hidden") + 1]) if "--hidden" in sys.argv else 768
    if a and a[0] == "teacher-ft":
        out = a[1]
        teacher(mp or "models/bert_base_uncased", hd, False).to_disk(out)
        print(out)
        return
    for name, cfg in (
        ("config_en_student.cfg", student()),
        ("config_en_teacher_ft.cfg", teacher("models/bert_base_uncased", 768, False)),
        ("config_en_teacher_frozen.cfg", teacher("models/bert_base_uncased", 768, True)),
        ("config_en_teacher_large_ft.cfg", teacher("models/bert_large_uncased", 1024, False)),
    ):
        cfg.to_disk(here / name)
        Config().from_disk(here / name, interpolate=False)       # re-parse what was written
        print(here / name)


if __name__ == "__main__":
    main()
