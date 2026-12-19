#!/usr/bin/env python
"""Convert a trained `sud.TinyBertPlusHash.v1` (torch) model directory into one whose tok2vec is the
torch-free `sud.TinyBertPlusHashNumpy.v1`, with every weight and the vocab SEALED in `tok2vec/model`.

    seal_tinybert_tok2vec.py SRC_MODEL_DIR OUT_MODEL_DIR

Needs torch + transformers (TRAINING environment only); the OUTPUT needs neither. Everything except
`config.cfg`'s tok2vec block and the `tok2vec/model` file is copied byte for byte (parser/model, tagger/model,
morphologizer, ... are therefore identical -- the script verifies it and prints the hashes).
The converted tok2vec is checked against the torch one on a fixed set of strings before anything is written.
"""
import argparse
import sys, hashlib, pathlib, shutil, sys

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_code  # noqa: F401,E402
import spacy  # noqa: E402
from spacy.tokens import Doc  # noqa: E402
from thinc.api import Config  # noqa: E402

import sud_tinybert_infer as inf  # noqa: E402


def torch_module(tok2vec_model):
    bert_model = tok2vec_model.layers[0]            # the TinyBertTok2Vec model inside concatenate(...)
    return bert_model, bert_model.layers[0].shims[0]._model


def weights_from_torch(mod, source, tokenizer_cfg):
    sd = {k: v.detach().cpu().numpy() for k, v in mod.bert.state_dict().items()}
    cfg = mod.bert.config
    assert cfg.hidden_act == "gelu" and getattr(cfg, "position_embedding_type", "absolute") == "absolute" and mod.mix
    assert isinstance(mod.proj, __import__("torch").nn.Identity), "projection layer not supported"
    e = "embeddings."
    w = {"word": sd[e + "word_embeddings.weight"], "pos": sd[e + "position_embeddings.weight"],
         "type0": sd[e + "token_type_embeddings.weight"][0], "emb_g": sd[e + "LayerNorm.weight"],
         "emb_b": sd[e + "LayerNorm.bias"], "mix_logits": mod.mix_logits.detach().cpu().numpy(),
         "gamma": mod.gamma.detach().cpu().numpy()}
    for i in range(cfg.num_hidden_layers):
        L, p = f"encoder.layer.{i}.", f"l{i}."
        for short, name in (("q", "attention.self.query"), ("k", "attention.self.key"), ("v", "attention.self.value"),
                            ("o", "attention.output.dense"), ("i", "intermediate.dense"), ("f", "output.dense")):
            w[p + short + "_w"] = sd[L + name + ".weight"].T          # torch Linear is (out, in)
            w[p + short + "_b"] = sd[L + name + ".bias"]
        w[p + "ao_g"], w[p + "ao_b"] = sd[L + "attention.output.LayerNorm.weight"], sd[L + "attention.output.LayerNorm.bias"]
        w[p + "fo_g"], w[p + "fo_b"] = sd[L + "output.LayerNorm.weight"], sd[L + "output.LayerNorm.bias"]
    lower = bool(tokenizer_cfg.get("do_lower_case", True))
    strip = tokenizer_cfg.get("strip_accents")      # HF: None follows `lowercase`
    strip = lower if strip is None else strip
    meta = {"hidden": cfg.hidden_size, "heads": cfg.num_attention_heads, "layers": cfg.num_hidden_layers,
            "eps": float(cfg.layer_norm_eps), "source": source,
            # casing/accents of the encoder's own normaliser: uncased English, CASED Korean (no NFD of Hangul)
            "lowercase": lower, "strip_accents": bool(strip)}
    return meta, w


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--vocab", default=None, help="default: vocab.txt beside the config's model_path")
    ap.add_argument("--fp16", choices=("off", "word", "all"), default="off",
                    help="store tensors as float16 in tok2vec/model (compute stays float32): `word` = the embedding matrix "
                         "only, `all` = every tensor but the mix logits and gamma. Recorded in the sealed meta.")
    ap.add_argument("--int8-word", default="off",
                    help="store the word-embedding matrix as int8 with a float16 scale per group of columns: `row` = one scale "
                         "per row, or an integer group width (e.g. 52 = 6 scales per 312-wide row). Dequantised per gathered "
                         "row; recorded in the sealed meta under storage.int8. Combine with --fp16 all for the other tensors.")
    ap.add_argument("--source", default="huawei-noah/TinyBERT_General_4L_312D (Apache-2.0)",
                    help="provenance string sealed into the weights (the ko arm: lassl/bert-ko-small (Apache-2.0))")
    a = ap.parse_args()
    src, out = pathlib.Path(a.src), pathlib.Path(a.out)
    nlp = spacy.load(src)
    t2v = nlp.get_pipe("tok2vec")
    bert_model, mod = torch_module(t2v.model)
    model_path = pathlib.Path(t2v.model.layers[0].attrs["model_path"])
    import json
    tcfg_path = model_path / "tokenizer_config.json"
    tcfg = json.loads(tcfg_path.read_text()) if tcfg_path.exists() else {}
    meta, w = weights_from_torch(mod, a.source, tcfg)
    char_map = bert_model.attrs.get("char_map") or {}
    if char_map:
        assert all(len(k) == 1 and len(v) == 1 for k, v in char_map.items()), "char_map must be one char -> one char"
        meta["char_map"] = dict(char_map)
        print(f"char_map sealed: {len(char_map)} characters")
    vocab = pathlib.Path(a.vocab or model_path / "vocab.txt").read_text(encoding="utf-8").split("\n")
    if vocab and vocab[-1] == "":
        vocab.pop()
    assert len(vocab) == w["word"].shape[0], (len(vocab), w["word"].shape)
    if a.fp16 != "off":
        keys = ["word"] if a.fp16 == "word" else sorted(k for k in w if k not in ("mix_logits", "gamma"))
        meta["storage"] = {"dtype": "float16", "keys": keys}
    if a.int8_word != "off":
        group = w["word"].shape[1] if a.int8_word == "row" else int(a.int8_word)
        w["word"], w["word.scale"] = inf.quantize_rows(w["word"], group)
        st = meta.setdefault("storage", {"dtype": "float16", "keys": []})
        st["keys"] = sorted((set(st["keys"]) - {"word"}) | {"word.scale"})
        st["int8"] = {"keys": ["word"], "scales": {"word": "word.scale"}, "group": group}
        print(f"word matrix -> int8, {w['word'].shape[1] // group} scale(s) per row (group {group})")

    cfg = Config().from_disk(src / "config.cfg", interpolate=False)
    blk = cfg["components"]["tok2vec"]["model"]
    assert blk["@architectures"] == "sud.TinyBertPlusHash.v1"
    new = {"@architectures": "sud.TinyBertPlusHashNumpy.v1", "hidden": meta["hidden"], "max_len": blk["max_len"],
           "embed": blk["embed"], "encode": blk["encode"]}
    if char_map:
        new["char_map_size"] = len(char_map)   # the loader refuses weights whose sealed map has a different size
    cfg["components"]["tok2vec"]["model"] = new
    from spacy.util import registry as sreg
    np_model = sreg.resolve({"m": new}, validate=True)["m"]
    shim = np_model.layers[0].shims[0].set_weights(meta, vocab, w)
    shim.max_len = int(blk["max_len"])
    # CNN branch: identical structure, so the torch model's second layer serialises straight into the twin
    np_model.layers[1].from_bytes(t2v.model.layers[1].to_bytes())
    # dims of the concatenation itself: an un-initialised twin has no `nO`, and spaCy's Tok2Vec.predict reads it for an
    # EMPTY batch (nlp("") then raised "Cannot get dimension 'nO'"). Copy every dim the trained model had set.
    for dim in ("nO", "nI"):
        if t2v.model.has_dim(dim) and t2v.model.get_dim(dim) is not None:
            np_model.set_dim(dim, t2v.model.get_dim(dim))
    assert np_model.get_dim("nO") == t2v.model.get_dim("nO"), "twin and torch tok2vec disagree on width"

    # --- check the twin against the torch tok2vec before writing anything
    texts = ["The quick brown fox jumps over the lazy dog .", "  ", "Don't panic : naïve café ﬁne 北京 !", "x " * 400,
             "대한민국의 수도는 서울 입니다 .", "한국어 ABC Café 北京 ﬁne ㅋㅋ ! ".strip(),
             "我 愛 台灣 的 學習 與 國語 體系 ， 雜誌 ！", "龍 門 鬥 爭 麼 ［SEP］ 乾 隻 ABC 123"]
    docs = [Doc(nlp.vocab, words=t.split() if t.strip() else [" "]) for t in texts] + [Doc(nlp.vocab, words=[])]
    a_, b_ = t2v.model.predict(docs), np_model.predict(docs)
    worst = max((float(abs(x - y).max()) if len(x) else 0.0) for x, y in zip(a_, b_))
    print("pre-write max |torch - numpy| over probe docs:", worst)
    # float16 STORAGE rounds the weights, so the twin can no longer match to 1e-4; the full-pipeline accuracy of the
    # installed wheel is what decides that arm (scripts/verify_ko_release.sh), this only catches a broken conversion
    assert worst < (1e-4 if "storage" not in meta else 0.25), worst

    shutil.copytree(src, out, dirs_exist_ok=False)
    cfg.to_disk(out / "config.cfg")
    (out / "tok2vec" / "model").write_bytes(np_model.to_bytes())
    for comp in ("parser", "tagger", "morphologizer", "lemmatizer"):
        if (src / comp / "model").exists():
            same = sha(src / comp / "model") == sha(out / comp / "model")
            print(f"{comp}/model byte-identical: {same}")
            assert same
    print("wrote", out, "tok2vec/model bytes:", (out / "tok2vec" / "model").stat().st_size)


if __name__ == "__main__":
    main()
