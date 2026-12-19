#!/usr/bin/env python
"""Derive the la TEACHER and STUDENT configs from the shipped lemma-vector parser recipe (configs/config_la_lemvec.cfg).

    make_la_teacher_config.py teacher OUT.cfg [--encoder latin-bert|xlmr-base|xlmr-large|PATH] [--frozen]
    make_la_teacher_config.py student OUT.cfg

TEACHER = the SAME stack the student has (frozen, annotating morphologiser + lemmatiser sourced from training_la_aug_lemma/model-best
in FRONT of the parser; tok2vec embed = sud.LemmaVecFeatsEmbed.v1 reading the lemma-vector table and the twelve per-feature
morphology tables; transition parser, orthographic augmenter, max_epochs = -1), with ONE change: the tok2vec is the pretrained
transformer (learned mix of all layers, fine-tuned) CONCATENATED with that CNN branch (`sud.AutoTransformerPlusHash.v1`, widths
768 + 96 = 864, or 1024 + 96 for XLM-R large). So a teacher-minus-student gap is attributable to the encoder alone. Fine-tuning
mode: warmup_linear 1000 / 20000, peak 1e-4 (the lzh recipe), batcher spacy.batch_by_words 1000 max (unchanged).

STUDENT = configs/config_la_lemvec.cfg with only: paths, label directory (collected over the rewritten corpus), step budget
(max_steps 40000, patience 6000 for BOTH arms) and a LAS-ONLY checkpoint selector. The shipped selector is tag_acc 0.5 + dep_las 0.25
+ dep_uas 0.25, i.e. half the checkpoint choice rides on the tagger (docs/latin.md, train_la_lemvec.sh: LAS peaked at step 17 800,
TAG at 18 400). The silver docs carry the TEACHER's tags, so a tag-weighted selector would favour one arm for reasons unrelated to
parsing; both arms use the same LAS-only selector.

CORPUS (see README "Corpus"): train = distill/la/corpus_la_ruled_20261031 macron train (586 604 tokens, + udep_ruled rules);
dev = distill/la/corpus_la_ruled_20261031/dev (plain + macron). Test = plain test of the same directory.

Validated with thinc Config(interpolate=False): never interpolate, `${paths.train}` resolves to null and breaks CLI path overrides (E913).
"""
import argparse
import json
import pathlib
import sys

from thinc.api import Config

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE = "configs/config_la_lemvec.cfg"
CORPUS = "distill/la/corpus_la_ruled_20261031"
P = "la_ittbproiel-sud"
LABELS = "distill/la/labels_la_ruled"

ENCODERS = {   # name -> (HF id, hidden size, lowercasing/glide char map needed?)
    "latin-bert": ("latincy/latin-bert", 768, True),
    "xlmr-base": ("FacebookAI/xlm-roberta-base", 768, False),
    "xlmr-large": ("FacebookAI/xlm-roberta-large", 1024, False),
}


def latin_char_map(path):
    """One-to-one character map for an UNCASED Latin BERT: lower-case, macron/breve vowels to plain, j -> i, v -> u.
    (Latin BERT's own preprocessing folds j/v this way; its tokenizer.json lower-cases but is not documented to fold them.)"""
    m = {}
    for up in "ABCDEFGHIKLMNOPQRSTUXYZ":
        m[up] = up.lower()
    m.update({"J": "i", "j": "i", "V": "u", "v": "u"})
    for plain, marked in (("a", "āăĀĂ"), ("e", "ēĕĒĔ"), ("i", "īĭĪĬ"), ("o", "ōŏŌŎ"), ("u", "ūŭŪŬ"), ("y", "ȳȲ")):
        for c in marked:
            m[c] = plain
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(m, open(path, "w", encoding="utf8"), ensure_ascii=False, indent=0)
    return path


def build(mode, out, encoder, frozen, hidden, steps):
    cfg = Config().from_disk(ROOT / BASE, interpolate=False)
    cfg["paths"]["train"] = f"{CORPUS}/{P}-train.relabeled_ext.macron.udep_ruled.spacy"
    cfg["paths"]["dev"] = f"{CORPUS}/dev"
    for comp in ("tagger", "parser"):
        cfg["initialize"]["components"][comp]["labels"]["path"] = f"{LABELS}/{comp}.json"
    cfg["training"]["max_steps"] = 40000
    cfg["training"]["patience"] = 6000
    cfg["training"]["score_weights"].update({"tag_acc": 0.0, "dep_uas": 0.0, "dep_las": 1.0})
    if mode == "teacher":
        hf, hid, needs_map = ENCODERS.get(encoder, (encoder, 768, False))
        old = cfg["components"]["tok2vec"]["model"]
        embed, enc = dict(old["embed"]), dict(old["encode"])
        # the CNN branch keeps width 96 exactly as the student's (a literal, because interpolate=False leaves ${...} unresolved)
        embed["width"] = enc["width"] = 96
        model = {"@architectures": "sud.AutoTransformerPlusHash.v1", "model_path": hf, "width": 0, "mix": True,
                 "dropout": 0.1, "max_len": 256, "freeze": frozen, "embed": embed, "encode": enc}
        if needs_map:
            model["char_map"] = latin_char_map("distill/la/latin_bert_char_map.json")
        cfg["components"]["tok2vec"]["model"] = model
        width = hid + 96
        for comp in ("tagger", "parser"):
            cfg["components"][comp]["model"]["tok2vec"]["width"] = width
        cfg["components"]["parser"]["model"]["hidden_width"] = hidden
        cfg["training"]["max_steps"] = steps
        cfg["training"]["patience"] = 4000
        cfg["training"]["eval_frequency"] = 500
        if not frozen:
            cfg["training"]["optimizer"]["learn_rate"] = {"@schedules": "warmup_linear.v1", "warmup_steps": 1000,
                                                          "total_steps": steps, "initial_rate": 1e-4}
    cfg.to_disk(out)
    # validate: re-read WITHOUT interpolation, and check the structure the training run will rely on
    chk = Config().from_disk(out, interpolate=False)
    assert chk["nlp"]["pipeline"][:2] == ["morphologizer", "lemmatizer"]
    assert chk["training"]["frozen_components"] == chk["training"]["annotating_components"] == ["morphologizer", "lemmatizer"]
    assert chk["training"]["max_epochs"] == -1 and chk["corpora"]["train"]["shuffle"] is True
    assert chk["corpora"]["train"]["augmenter"]["@augmenters"] == "sud.la_orth_variants.v1"
    print(f"{out}: {mode}" + (f" encoder={encoder} frozen={frozen} width={chk['components']['parser']['model']['tok2vec']['width']}"
                                if mode == "teacher" else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["teacher", "student"])
    ap.add_argument("out")
    ap.add_argument("--encoder", default="latin-bert", help="latin-bert | xlmr-base | xlmr-large | a local path / HF id")
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--hidden", type=int, default=128, help="parser hidden width; 128 = the shipped student's")
    ap.add_argument("--steps", type=int, default=20000)
    a = ap.parse_args()
    build(a.mode, a.out, a.encoder, a.frozen, a.hidden, a.steps)
