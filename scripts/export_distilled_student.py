#!/usr/bin/env python
"""Turn a distill_sikubert.py ckpt.pt into a plain HF directory the parser can load.

    export_distilled_student.py CKPT.pt TEACHER_TOKENIZER_DIR OUT_DIR

The tokenizer is the TEACHER's (the student shares its vocab); only config + weights are the student's.
"""
import json, shutil, sys, pathlib
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, BertConfig, BertModel

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from distill_sikubert import build_student

ckpt, teacher_dir, out = sys.argv[1:4]
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
teacher = SimpleNamespace(config=BertConfig.from_pretrained(teacher_dir))
student = build_student(teacher, SimpleNamespace(dropout=0.1))
student.load_state_dict(ck["student"])
out = pathlib.Path(out)
student.save_pretrained(out)
AutoTokenizer.from_pretrained(teacher_dir).save_pretrained(out)
shutil.copyfile(pathlib.Path(teacher_dir) / "vocab.txt", out / "vocab.txt")
(out / "distill_info.json").write_text(json.dumps({"step": ck["step"], "tokens": ck["tokens"]}))
print(f"exported step {ck['step']} ({ck['tokens']/1e6:.1f}M tokens) -> {out}")
