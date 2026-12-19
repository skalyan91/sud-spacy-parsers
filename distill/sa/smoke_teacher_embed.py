#!/usr/bin/env python
"""Plumbing check for sa_teacher_embed.py with NO download: a tiny randomly initialised BERT whose
vocabulary is the Devanagari block, built in a temp dir. Proves forward shape, the IAST->Devanagari
transform, first-piece gather, and that a gradient reaches the encoder through thinc (fine-tuning works)."""
import pathlib, sys, tempfile
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import spacy
from spacy.tokens import Doc
from transformers import BertConfig, BertModel, BertTokenizerFast
import sa_teacher_embed as E

d = pathlib.Path(tempfile.mkdtemp())
vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [chr(c) for c in range(0x0900, 0x0980)]
(d / "vocab.txt").write_text("\n".join(vocab), encoding="utf8")
BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=False).save_pretrained(d)
BertModel(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64)).save_pretrained(d)
v = spacy.blank("xx").vocab
docs = [Doc(v, words=w) for w in (["nāradaṃ", "paripapraccha", "vālmīkir"], ["tapasvī", "varam"])]
m = E.SaHFTok2Vec(str(d), width=16, dropout=0.0, freeze=False, deva=True)
m.initialize(X=docs)
Y, bp = m(docs, is_train=True)
assert [y.shape for y in Y] == [(3, 16), (2, 16)], [y.shape for y in Y]
ids, mask, gather, n = E._encode(docs, str(d), 64, True)
unk = (ids == 1).sum()
print("shapes ok", [y.shape for y in Y], "| [UNK] pieces:", int(unk), "of", int(mask.sum()))
bp([np.ones_like(y) for y in Y])
g = [p.grad for p in m.layers[0].shims[0]._model.enc.parameters() if p.grad is not None]
assert g and sum(float(x.abs().sum()) for x in g) > 0, "no gradient reached the encoder"
print("gradient reaches the encoder: OK (", len(g), "tensors )")
print(E._word("vālmīkir", True), E._word("‖", True))
