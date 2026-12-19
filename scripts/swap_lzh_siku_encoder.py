#!/usr/bin/env python
"""Put the distilled-SikuBERT encoder and the parser trained on it into an assembled lzh arm.

    swap_lzh_siku_encoder.py IN_MODEL SEALED_ARM OUT_MODEL

IN_MODEL    the arm that ships today (`training_lzh_seg_sud_adjfix_mft_sikumorph`): tok2vec (96-wide hash CNN), parser,
            morphologizer, multi-field tagger, sud_subject, sud_shared.
SEALED_ARM  `seal_tinybert_tok2vec.py` output for `training_lzh_siku_final_h256_s0`: numpy `sud.TinyBertPlusHashNumpy.v1`
            tok2vec (+ its parser).

WHICH COMPONENTS LISTEN TO THE SHARED tok2vec -- the parser, AND the multi-field tagger (`Tok2VecListener`, upstream
"tok2vec", frozen when it was trained). Replacing tok2vec outright would hand the tagger an encoder it never saw, and
every weight in it would read garbage with no error. So the OLD encoder stays, as the component `tok2vec_tag`, and only the
tagger listens to it; the NEW `tok2vec` feeds the parser alone. The tagger is therefore byte-identical, and so are the
morphologizer (own HashEmbedCNN), `sud_shared` (own embed) and the rule pipes (no encoder).

ORDER MATTERS: at inference a listener reads `doc.tensor`, which is whatever tok2vec ran LAST. So the pipeline is
[tok2vec, parser, tok2vec_tag, morphologizer, tagger, ...]: the parser runs straight after the new encoder, the old one
runs just before the tagger (the first version put both tok2vec first and the parser read the 96-wide tensor).

The parser's listener said `upstream = "*"`, which would now attach to BOTH tok2vec components (the last to run wins the
batch). It is pinned to "tok2vec" here; the listener has no weights, so nothing else changes.
"""
import argparse
import hashlib
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_code  # noqa: F401,E402
import importlib  # noqa: E402
import spacy  # noqa: E402
from thinc.api import Config  # noqa: E402


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_model"); ap.add_argument("sealed"); ap.add_argument("out_model")
    ap.add_argument("--import", dest="imports", action="append", default=[],
                    help="extra module to import first (registers a tokenizer/component the IN_MODEL needs; zh: zh_script) -- "
                         "the same swap serves zh, whose parser and XPOS tagger are wired exactly as lzh's")
    a = ap.parse_args()
    for mod in ["sud_tinybert_infer"] + a.imports:
        importlib.import_module(mod)
    src, new, out = pathlib.Path(a.in_model), pathlib.Path(a.sealed), pathlib.Path(a.out_model)
    old_cfg = Config().from_disk(src / "config.cfg", interpolate=False)
    new_cfg = Config().from_disk(new / "config.cfg", interpolate=False)
    if old_cfg["nlp"]["pipeline"][:2] != ["tok2vec", "parser"]:
        raise SystemExit(f"{src}: expected pipeline to start [tok2vec, parser], got {old_cfg['nlp']['pipeline']}")
    if new_cfg["components"]["tok2vec"]["model"]["@architectures"] != "sud.TinyBertPlusHashNumpy.v1":
        raise SystemExit(f"{new}: tok2vec is not sealed (run seal_tinybert_tok2vec.py first)")

    # ---- disk: old tok2vec -> tok2vec_tag, new tok2vec + parser in
    if out.exists():
        raise SystemExit(f"{out} exists")
    shutil.copytree(src, out)
    (out / "tok2vec").rename(out / "tok2vec_tag")
    shutil.copytree(new / "tok2vec", out / "tok2vec")
    shutil.rmtree(out / "parser")
    shutil.copytree(new / "parser", out / "parser")

    # ---- config
    cfg = old_cfg
    comps = cfg["components"]
    comps["tok2vec_tag"] = comps["tok2vec"]
    comps["tok2vec"] = new_cfg["components"]["tok2vec"]
    comps["parser"] = new_cfg["components"]["parser"]
    lst = comps["parser"]["model"]["tok2vec"]
    assert lst["@architectures"] == "spacy.Tok2VecListener.v1", lst
    lst["upstream"] = "tok2vec"
    tl = comps["tagger"]["model"]["tok2vec"]["tok2vec"]
    assert tl["@architectures"] == "spacy.Tok2VecListener.v1" and tl["upstream"] == "tok2vec", tl
    tl["upstream"] = "tok2vec_tag"
    pipe = list(cfg["nlp"]["pipeline"])
    pipe.insert(pipe.index("parser") + 1, "tok2vec_tag")
    cfg["nlp"]["pipeline"] = pipe
    for k in ("frozen_components", "annotating_components"):
        v = list(cfg["training"][k])
        if "tok2vec" in v and "tok2vec_tag" not in v:
            v.append("tok2vec_tag")
        cfg["training"][k] = v
    cfg.to_disk(out / "config.cfg")

    # ---- reload (resolves every listener) and rewrite meta from the loaded pipeline
    nlp = spacy.load(out)
    print("pipeline:", nlp.pipe_names)
    t_tag, t_new = nlp.get_pipe("tok2vec_tag"), nlp.get_pipe("tok2vec")
    print("listeners  tok2vec    :", sorted(t_new.listening_components))
    print("listeners  tok2vec_tag:", sorted(t_tag.listening_components))
    assert t_new.listening_components == ["parser"], t_new.listening_components
    assert t_tag.listening_components == ["tagger"], t_tag.listening_components
    final = out.with_name(out.name + ".tmp")
    nlp.to_disk(final)
    shutil.rmtree(out)
    final.rename(out)
    for comp in ("tagger", "morphologizer", "sud_shared", "sud_subject"):
        if (src / comp).exists():
            for f in sorted((src / comp).glob("*")):
                same = sha(f) == sha(out / comp / f.name)
                print(f"  {comp}/{f.name} byte-identical: {same}")
                assert same, (comp, f.name)
    assert sha(src / "tok2vec" / "model") == sha(out / "tok2vec_tag" / "model")
    print("wrote", out)


if __name__ == "__main__":
    main()
