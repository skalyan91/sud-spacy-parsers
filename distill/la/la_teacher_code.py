"""Single `--code` entry point for the la teacher (spacy train takes ONE file).

Registers `sud.AutoTransformerPlusHash.v1`: the SAME tok2vec shape as scripts/sud_tinybert_embed.TinyBertPlusHash.v1
(a learned softmax mix of ALL hidden states of a pretrained transformer, concatenated per token with spaCy's own hash-embed
CNN), but loaded through `transformers.AutoModel`, so it accepts a RoBERTa-architecture checkpoint (XLM-R) as well as a BERT one
(Latin BERT, mBERT). `BertModel.from_pretrained` on an XLM-R checkpoint does not fail loudly: it drops the position-id offset
and the 1-row token-type table and loads a model that trains and is wrong.

For a BertModel checkpoint (latincy/latin-bert) the existing `sud.TinyBertPlusHash.v1` is exactly equivalent and also works.

Everything else (word -> piece alignment, first-piece gather, chunking at `max_len`, the optional one-to-one `char_map` applied to the
words BEFORE piece lookup, the thinc wrapper) is IMPORTED from scripts/sud_tinybert_embed.py, which is not modified.
The `embed` handed in by the config is `sud.LemmaVecFeatsEmbed.v1`, i.e. the CNN branch reads the lemma vectors and per-feature
morphology that the frozen morphologiser/lemmatiser annotate, exactly as in the student. NOT shippable (torch + >400 MB).
"""
import json
import pathlib
import sys

_SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
import seg_code  # noqa: E402,F401  (GoldTokCorpus reader, la tokeniser, la_orth augmenter, LemmaVecFeatsEmbed)
import sud_lemmavec_embed  # noqa: E402,F401  (sud.LemmaVecFeatsEmbed.v1)
import sud_tinybert_embed as tb  # noqa: E402

import torch  # noqa: E402
from spacy import registry  # noqa: E402
from spacy.ml.models.tok2vec import build_Tok2Vec_model  # noqa: E402
from thinc.api import Model, PyTorchWrapper_v2, concatenate  # noqa: E402
from transformers import AutoConfig, AutoModel  # noqa: E402


class _AutoMix(torch.nn.Module):
    """tb._BertMix with AutoModel in place of BertModel; the forward pass is identical."""

    def __init__(self, path, width, mix, dropout, freeze=False):
        super().__init__()
        self.bert = AutoModel.from_pretrained(path, add_pooling_layer=False)
        cfg = self.bert.config
        hidden = cfg.hidden_size
        self.mix, self.freeze = mix, freeze
        if freeze:
            self.bert.requires_grad_(False)
        if mix:
            self.mix_logits = torch.nn.Parameter(torch.zeros(cfg.num_hidden_layers + 1))
        if mix or freeze:
            self.gamma = torch.nn.Parameter(torch.ones(1))
        self.drop = torch.nn.Dropout(dropout)
        self.proj = torch.nn.Identity() if width in (0, hidden) else torch.nn.Linear(hidden, width)

    forward = tb._BertMix.forward


def AutoTransformerTok2Vec(model_path, width=0, mix=True, dropout=0.1, max_len=256, freeze=False, char_map=""):
    hidden = AutoConfig.from_pretrained(model_path).hidden_size
    out = width or hidden
    wrapper = PyTorchWrapper_v2(_AutoMix(model_path, out, mix, dropout, freeze), convert_inputs=tb._convert_inputs)
    return Model("sud.auto_transformer_tok2vec", tb._forward, layers=[wrapper], dims={"nO": out},
                 attrs={"model_path": model_path, "max_len": max_len,
                        "char_map": json.load(open(char_map, encoding="utf8")) if char_map else {}})


@registry.architectures.register("sud.AutoTransformerPlusHash.v1")
def AutoTransformerPlusHash(embed, encode, model_path: str, width: int = 0, mix: bool = True, dropout: float = 0.1,
                            max_len: int = 256, freeze: bool = False, char_map: str = ""):
    tr = AutoTransformerTok2Vec(model_path, width, mix, dropout, max_len, freeze, char_map)
    return concatenate(tr, build_Tok2Vec_model(embed, encode))
