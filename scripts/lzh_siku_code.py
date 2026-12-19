"""Single `--code` entry point (spacy train takes ONE file): seg_code (the gold-token reader and the custom
`lzh` language / tokenisers) plus the TinyBERT-style tok2vec."""
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_code  # noqa: F401
import sud_tinybert_embed  # noqa: F401  (sud.TinyBertPlusHash.v1)
