#!/usr/bin/env python
"""Prove the torch-free WordPiece in sud_tinybert_infer.py reproduces the HF tokenizer the encoder was trained with.

    check_wordpiece_parity.py ENCODER_DIR [TEXT_FILE ...]

ENCODER_DIR holds vocab.txt + tokenizer_config.json (the same dir `model_path` names). Compared WORD BY WORD, the way
`sud_tinybert_embed._encode` calls the tokenizer (`is_split_into_words=True`, no special tokens): every vocab entry (with
and without its `##`), random CJK / Latin / mixed / control strings, and every whitespace-separated word of any TEXT_FILE
given. Prints the number of words compared and the first differences; exit status 1 on any difference.
"""
import pathlib, random, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import json  # noqa: E402

from transformers import AutoTokenizer  # noqa: E402

import sud_tinybert_infer as inf  # noqa: E402


def main():
    d = pathlib.Path(sys.argv[1])
    vocab = d.joinpath("vocab.txt").read_text(encoding="utf-8").split("\n")
    if vocab and vocab[-1] == "":
        vocab.pop()
    tcfg = json.loads(d.joinpath("tokenizer_config.json").read_text()) if d.joinpath("tokenizer_config.json").exists() else {}
    lower = bool(tcfg.get("do_lower_case", True))
    strip = tcfg.get("strip_accents")
    strip = lower if strip is None else bool(strip)
    hf = AutoTokenizer.from_pretrained(str(d), use_fast=True)
    mine = inf.WordPiece(vocab, lowercase=lower, strip_accents=strip)
    unk = hf.unk_token_id

    words = set()
    for t in vocab:
        words.add(t)
        words.add(t[2:] if t.startswith("##") else t)
    rng = random.Random(0)
    ranges = [(0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF), (0xF900, 0xFAFF), (0x2E80, 0x2FDF),
              (0x3000, 0x303F), (0xFF00, 0xFFEF), (0x0020, 0x024F), (0x0370, 0x03FF), (0x0400, 0x04FF),
              (0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3040, 0x30FF), (0x2000, 0x206F), (0x0300, 0x036F)]
    pool = [chr(c) for lo, hi in ranges for c in rng.sample(range(lo, hi + 1), min(400, hi - lo + 1))]
    pool += list("　​ \t\n\x00\x07İıẞß") + ["[CLS]", "[SEP]", "[UNK]", "[MASK]", "[PAD]"]
    for _ in range(60000):
        n = rng.choice([1, 1, 2, 3, 5, 8, 15, 40, 120])
        words.add("".join(rng.choice(pool) for _ in range(n)))
    for f in sys.argv[2:]:
        for line in pathlib.Path(f).read_text(encoding="utf-8", errors="replace").splitlines():
            words.update(line.split())
    words = sorted(w for w in words if w.strip() != "" or w)  # whitespace-only words are [UNK]-fallback upstream
    bad = []
    for i in range(0, len(words), 2000):
        chunk = words[i:i + 2000]
        enc = hf(chunk, is_split_into_words=True, add_special_tokens=False)
        # one word per sequence element: HF treats the list as ONE pre-tokenised sequence; collect per word_id
        per = [[] for _ in chunk]
        for pos, wid in enumerate(enc.word_ids()):
            if wid is not None:
                per[wid].append(enc["input_ids"][pos])
        for w, ref in zip(chunk, per):
            got = mine.word(w)
            if (ref or [unk]) != (got or [unk]):
                bad.append((w, ref, got))
    print(f"compared {len(words)} words (vocab {len(vocab)}, lowercase={lower}, strip_accents={strip}): {len(bad)} differ")
    for w, ref, got in bad[:15]:
        print("  ", repr(w), "HF", ref, "mine", got)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
