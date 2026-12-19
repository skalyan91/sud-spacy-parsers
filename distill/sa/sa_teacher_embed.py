#!/usr/bin/env python
"""A pretrained Hugging Face encoder as an INPUT CHANNEL of the sa arc-factored decoder's encoder.

`sud.SaHFTok2Vec.v1` is a thinc `Model[List[Doc], List[Floats2d]]` (one row per spaCy token), a close
copy of scripts/sud_tinybert_embed.py's `TinyBertTok2Vec`, with the three things sa needs that it does not do:

  1. ANY `AutoModel` (BERT, RoBERTa, XLM-R, MuRIL, IndicBERT), not `BertModel` only.
  2. A WORD TRANSFORM before word-piece lookup: the Devanagari-vocabulary models (tanuj437/SanskritBERT,
     google/muril-base-cased, ai4bharat/IndicBERTv2-MLM-only) read Devanagari, the treebank is IAST, and
     the repo's TinyBert `char_map` is a per-CHARACTER map, which IAST -> Devanagari is not (inherent `a`,
     conjuncts, vowel signs). `docs/sanskrit-bert-channel.md` found exactly this: IAST fed to SanskritBERT
     came out as 100 % [UNK] and was only fixed by transliterating first (33 % [UNK] after).
  3. The word is the NORMALISED token text (`token.norm_`, as the shipped analyser embed reads), so a
     sandhi-resolved MWT member is what the encoder sees, never the raw span.

It is concatenated BESIDE the shipped `sud.MultiHashEmbedFeats.v1` (which carries MORPH, hence
`Compound=Yes`, an INPUT the tokeniser supplies) and followed by the SAME depth-2 width-96 BiLSTM, so the
only thing that changes against the shipped recipe is "a pretrained encoder is also an input".

HAZARD 4: `model_path` is a HOST path serialised into the config. Fine for a teacher (never shipped, never
packaged: torch + hundreds of MB). A student must NOT depend on it, and does not: the student is the shipped
recipe, trained on more labelled text.

Only a TEACHER module: nothing here is imported by the shipped wheel.
"""
from typing import List

import torch
from spacy import registry
from spacy.tokens import Doc
from thinc.api import Model, PyTorchWrapper_v2, concatenate
from thinc.types import ArgsKwargs, Floats2d
from transformers import AutoModel, AutoTokenizer

_TOK = {}
_DEVA = {}


def _tokenizer(path):
    if path not in _TOK:
        _TOK[path] = AutoTokenizer.from_pretrained(path, use_fast=True)
    return _TOK[path]


def _word(w, deva):
    """IAST -> Devanagari for the models whose vocabulary is Devanagari (cached). `indic_transliteration`
    is called directly: importing scripts/sa_devanagari.py would register the `sa_deva` factory and risk E004
    next to the wheel's own copy."""
    if not deva or not any(c.isalpha() for c in w):
        return w
    if w not in _DEVA:
        from indic_transliteration.sanscript import DEVANAGARI, IAST, transliterate
        _DEVA[w] = transliterate(w, IAST, DEVANAGARI)
    return _DEVA[w]


class _HFMix(torch.nn.Module):
    def __init__(self, path, out, dropout, freeze):
        super().__init__()
        self.enc = AutoModel.from_pretrained(path)
        self.freeze = freeze
        if freeze:
            for p in self.enc.parameters():
                p.requires_grad = False
        n = self.enc.config.num_hidden_layers + 1
        self.w = torch.nn.Parameter(torch.zeros(n))
        self.scale = torch.nn.Parameter(torch.ones(1))
        self.drop = torch.nn.Dropout(dropout)
        self.proj = torch.nn.Linear(self.enc.config.hidden_size, out) if out != self.enc.config.hidden_size else torch.nn.Identity()

    def forward(self, ids, mask, gather):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze):
            hs = self.enc(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        mix = sum(w * h for w, h in zip(torch.softmax(self.w, 0), hs)) * self.scale
        flat = mix.reshape(-1, mix.shape[-1])
        return self.proj(self.drop(flat[gather]))


def _encode(docs: List[Doc], path: str, max_len: int, deva: bool):
    tok = _tokenizer(path)
    cls_id, sep_id, unk_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.unk_token_id, tok.pad_token_id
    chunks = []
    for doc in docs:
        words = [_word(t.norm_ or t.text, deva) for t in doc]
        if not words:
            continue
        enc = tok(words, is_split_into_words=True, add_special_tokens=False)
        pieces = [[] for _ in words]
        for pos, wid in enumerate(enc.word_ids()):
            if wid is not None:
                pieces[wid].append(enc["input_ids"][pos])
        ids, firsts = [cls_id], []
        for p in pieces:
            p = p or [unk_id]
            if len(ids) + len(p) > max_len - 1 and firsts:
                chunks.append((ids + [sep_id], firsts))
                ids, firsts = [cls_id], []
            firsts.append(len(ids))
            ids.extend(p[: max_len - 2])
        chunks.append((ids + [sep_id], firsts))
    width = max((len(c[0]) for c in chunks), default=2)
    ids = torch.full((len(chunks), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(chunks), width), dtype=torch.long)
    gather = []
    for r, (cids, firsts) in enumerate(chunks):
        ids[r, : len(cids)] = torch.tensor(cids)
        mask[r, : len(cids)] = 1
        gather.extend(r * width + f for f in firsts)
    return ids.numpy(), mask.numpy(), torch.tensor(gather, dtype=torch.long).numpy(), [len(d) for d in docs]


def _convert_inputs(model, X, is_train):
    device = model.shims[0].device
    args = tuple(torch.as_tensor(a, device=device) for a in X)
    return ArgsKwargs(args=args, kwargs={}), lambda dX: []


def _forward(model: Model, docs: List[Doc], is_train: bool):
    a = model.attrs
    ids, mask, gather, lengths = _encode(docs, a["model_path"], a["max_len"], a["deva"])
    Y, bp_inner = model.layers[0]((ids, mask, gather), is_train)

    def backprop(dYs):
        bp_inner(model.ops.flatten(dYs))
        return []

    return model.ops.unflatten(Y, lengths), backprop


@registry.architectures.register("sud.SaHFTok2Vec.v1")
def SaHFTok2Vec(model_path: str, width: int = 256, dropout: float = 0.1, max_len: int = 256,
                freeze: bool = False, deva: bool = True) -> Model[List[Doc], List[Floats2d]]:
    module = _HFMix(model_path, width, dropout, freeze)
    return Model("sud.sa_hf_tok2vec", _forward, layers=[PyTorchWrapper_v2(module, convert_inputs=_convert_inputs)],
                 dims={"nO": width}, attrs={"model_path": model_path, "max_len": max_len, "deva": deva})


def with_hash(hf: Model, hash_embed: Model) -> Model:
    """HF channel beside the shipped hash+MORPH embed, per token (width = hf nO + the embed's)."""
    return concatenate(hf, hash_embed)
