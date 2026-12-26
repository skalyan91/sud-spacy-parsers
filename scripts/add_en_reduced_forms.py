#!/usr/bin/env python
"""Split "wanna" the way EWT and GUM do, and lemmatise its first half.

    add_en_reduced_forms.py SRC_MODEL_DIR OUT_MODEL_DIR

spaCy's English exceptions already split "gonna" -> gon + na (NORM going / to) and "gotta" -> got + ta, matching the
treebanks, but not "wanna", which both treebanks split into wan + na (VERB, lemma "want" + PART "to"). Left whole, it
was one token aligned to two gold ones (all 24 in train/dev/test), and came out VERB/MD with lemma "wanna".

Two stock spaCy pieces, no custom code in the wheel:
  * tokenizer special cases "wanna" / "Wanna" -> wan + na, NORM want / to (as spaCy does for "gonna");
  * an `attribute_ruler` named `en_reduced_forms` after the lemmatiser, setting LEMMA "want" on wan whose NORM is
    "want" (special cases cannot set a lemma, and the edit-tree lemmatiser returns "wan").
The reloaded model is checked before the script reports success.
"""
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_code  # noqa: F401,E402  (opens arms whose tok2vec is the TinyBERT one)
import spacy  # noqa: E402
from spacy.symbols import NORM, ORTH  # noqa: E402

CASES = {"wanna": "wan", "Wanna": "Wan", "WANNA": "WAN"}


def main():
    src, out = map(pathlib.Path, sys.argv[1:3])
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    nlp = spacy.load(src)
    if "en_reduced_forms" in nlp.pipe_names:
        sys.exit("already has en_reduced_forms")
    for orth, first in CASES.items():
        nlp.tokenizer.add_special_case(orth, [{ORTH: first, NORM: "want"}, {ORTH: "NA" if orth.isupper() else "na", NORM: "to"}])
    ruler = nlp.add_pipe("attribute_ruler", name="en_reduced_forms", after="lemmatizer")
    ruler.add(patterns=[[{"LOWER": "wan", "NORM": "want"}]], attrs={"LEMMA": "want"})
    nlp.to_disk(out)
    # NOTICE/ and any other non-pipeline files travel with the model
    for p in src.iterdir():
        if not (out / p.name).exists():
            (shutil.copytree if p.is_dir() else shutil.copy2)(p, out / p.name)

    re = spacy.load(out)
    got = [(t.text, t.norm_, t.lemma_) for t in re("I wanna go. Wanna dance? a wanna-be")]
    toks = [t[0] for t in got]
    assert toks[:4] == ["I", "wan", "na", "go"] and toks[5:7] == ["Wan", "na"] and "wanna" in toks, toks
    assert all(t[2] == "want" for t in got if t[0] in ("wan", "Wan")), got
    assert all(t[1] == "to" for t in got if t[0] == "na"), got
    print("ok:", got)


if __name__ == "__main__":
    main()
