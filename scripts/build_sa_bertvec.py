#!/usr/bin/env python3
"""Distil a Sanskrit BERT into a static, PCA'd, LEMMA-keyed `.npz` table for the sa arc-factored
decoder's new `bertvec` channel -- following `build_lzh_sikubert_vectors.py`'s exact recipe (read
that file first; this is its adaptation), with the two differences the language and architecture
force:

  * KEYED BY LEMMA, not by character/surface form -- sa's existing `lemvec`/`lemvec_dep` channels
    in `sud_arcfactored_parser.py` are lemma-keyed (`scripts/sa_lemmavec_96.npz`), and this channel
    must compose the same way (`train_arcfactored.py`'s `lemma_vecs()` looks up `t.lemma_ or
    t.text`). A token's contextual state is accumulated under its GOLD LEMMA, not its (sandhi-
    inflected) surface form, so `kūpaḥ`/`kūpe`/`kūpam` all feed one `kūpa` row.
  * OUTPUT FORMAT is the project's `.npz {keys, vectors}` schema (`load_lemvec_table`'s contract),
    not a spaCy static-vector `.vec` text file -- matching `sa_lemmavec_96.npz`/`la_lemmavec_96.npz`
    directly, rather than lzh's route through a `.vec` file and a separate `build_lemma_vectors.py`
    PCA pass.

MODEL. `rajratnpranesh/DCS_sanskrit_bert` (the originally proposed candidate) loads without error
but is DEGENERATE: every position of every sentence returns the IDENTICAL hidden-state vector
(verified directly -- cosine similarity 1.000 between unrelated words in the same sentence, and
between sentences), so no information could possibly flow through it. `tanuj437/sanskrit-bert-pos`
fails to load at all under `AutoModel` (its checkpoint's parameter names don't match a plain
`BertModel`, so nothing transfers -- confirmed by inspecting the load report, not by a bare
exception). `tanuj437/SanskritBERT` loads cleanly (a real `BertModel` body, only the MLM head and
pooler are the expected mismatches) and gives SANE contextual embeddings on a plausibility check:
repeated occurrences of "aham" cluster at cos ~0.96, while unrelated word pairs sit at cos
0.59-0.67 -- the right shape (same-word tighter than different-word, nothing collapsed). Its own
model card states only "general literature, wikis, and classical texts", not DCS specifically --
used here for that reason.

⚠ ITS TOKENIZER'S BUNDLED `tokenizer.json` FAILS TO LOAD under this project's `tokenizers`
version (`TypeError: argument 'special_tokens': ...`) via `AutoTokenizer`, fast OR slow -- forcing
the concrete `BertTokenizer` class (which reads `vocab.txt` directly, bypassing the broken fast
tokenizer file) works cleanly.

⚠ THE MODEL'S VOCABULARY IS DEVANAGARI, NOT IAST -- checking it directly (`tk.get_vocab()`) shows
284/64004 entries contain even a Latin character, and those are almost all raw byte-fallback tokens
(`<0xC0>`, ...), not real IAST wordpieces. Feeding it this project's IAST treebank text directly (as
a first pass here did) makes nearly every real word tokenize to a single `[UNK]`, and the
"contextual" vectors that come out are contextualised UNK-token vectors, not lexical ones -- caught
by the SAME plausibility check the module docstring above cites, re-run BEFORE and AFTER this fix:
before, cosine similarity was pinned at 1.000 between EVERY pair of words checked (not just same-
word repeats), the unmistakable signature of a degenerate input regime; after transliterating IAST
-> Devanagari with `scripts/sa_devanagari.to_devanagari` (already shipped for the `sa_deva` output
component) before tokenising, same-word repeats cluster tighter (cos ~0.65) than distinct words
(~0.35-0.67, noisy but separated) and the token-level UNK rate on real sentences drops to ~33%
(still substantial -- oblique/sandhi-fused forms with visarga or conjunct clusters often have no
matching wordpiece -- but no longer wholesale). The LEMMA key stored in the output table stays IAST
(the treebank's own convention, and what `lemma_vecs()` looks up at train/inference time); only the
BERT-INPUT surface form is transliterated, exactly mirroring `sa_deva`'s own FORM-only scope.

⚠ LEAK-FREE BY CONSTRUCTION, NOT BY FILTERING. Unlike lzh (where the corpus IS the treebank's own
source and must be explicitly stripped of dev/test), this script's CONTEXTUAL ENCODING PASS never
reads sa's dev/test files at all -- only Vedic TRAIN (`corpus_sa_mwt_rl2/train.csl_mwt.conllu`,
which already folds in the UFAL train half) and the standalone UFAL train file. Dev/test lemmas
still get a ROW (via the embedding-table fallback below), just never a CONTEXTUAL one.
⚠ THIS DOES NOT, AND CANNOT, ADDRESS THE MODEL'S OWN PRETRAINING LEAK. `tanuj437/SanskritBERT`'s
training corpus is a third party's and cannot be cleaned by us; its overlap with sa's eval sets is
UNKNOWN (the model card names no specific corpus), unlike DCS_sanskrit_bert's documented ~10.7%
DCS/held-out sentence overlap -- but "unknown" is not "zero", and this is a ceiling on every figure
this channel produces. Stated again in docs/sanskrit-bert-channel.md.

⚠ PRUNE BY DIMENSION, NEVER BY VOCABULARY -- `--extra-lemmas` emits a row for every LEMMA across
ALL sa splits (Vedic train+dev+test, UFAL train+test), not just the leak-free encoding corpus's own
vocabulary. A lemma with no contextual average falls back to the mean of its BERT WORDPIECE
sub-tokens' INPUT embeddings (the pre-contextual lexicon) -- the direct lemma-level analogue of
lzh's per-character embedding-table fallback. A lemma whose wordpieces are ALL [UNK] gets no row at
all, never a zero row.

⚠ `--shuffle` WRITES THE CONTROL, and it is the only comparison worth reading -- see the lzh
script's own docstring for why (identical shapes/norms/parameter count, zero information).

Usage:
    build_sa_bertvec.py --out scripts/sa_bertvec_96.npz --dim 96
    build_sa_bertvec.py --out scripts/sa_bertvec_96_shuf.npz --dim 96 --shuffle \
        --from-npz scripts/sa_bertvec_96.npz
"""
import argparse
import collections
import pathlib
import sys

import numpy as np

VEDIC_TRAIN = "corpus_sa_mwt_rl2/train.csl_mwt.conllu"
UFAL_TRAIN = "assets_sa_ufal/SUD_Sanskrit-UFAL/sa_ufal_train.relabeled_ext.csl_mwt.conllu"

ALL_SPLITS = [
    VEDIC_TRAIN,
    "corpus_sa_mwt_rl2/sa_vedic-sud-dev.relabeled_ext.csl_mwt.conllu",
    "corpus_sa_mwt_rl2/sa_vedic-sud-test.relabeled_ext.csl_mwt.conllu",
    UFAL_TRAIN,
    "assets_sa_ufal/SUD_Sanskrit-UFAL/sa_ufal_test.relabeled_ext.csl_mwt.conllu",
]


def read_conllu_tokens(path):
    """Yields (sentence_forms, sentence_lemmas) per sentence -- real tokens only (skip n-m ranges
    and x.y empty nodes, exactly like `treebank_types` in the lzh script)."""
    forms, lemmas = [], []
    p = pathlib.Path(path)
    if not p.exists():
        print(f"  (missing, skipped: {path})", file=sys.stderr)
        return
    for line in p.open(encoding="utf-8"):
        line = line.rstrip("\n")
        if not line:
            if forms:
                yield forms, lemmas
            forms, lemmas = [], []
            continue
        if line.startswith("#"):
            continue
        f = line.split("\t")
        if len(f) < 4 or "-" in f[0] or "." in f[0]:
            continue
        forms.append(f[1])
        lemmas.append(f[2] or f[1])
    if forms:
        yield forms, lemmas


def lemma_vocab(paths):
    vocab = collections.Counter()
    for path in paths:
        for _, lemmas in read_conllu_tokens(path):
            for l in lemmas:
                vocab[l] += 1
    return vocab


def write_npz(path, rows, dim, normalize=True):
    keys = sorted(rows)
    M = np.stack([rows[k] for k in keys]).astype("float32")
    if normalize:
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    np.savez_compressed(path, keys=np.array(keys, dtype=object), vectors=M)


def shuffle_rows(rows, seed):
    """THE CONTROL -- see build_lzh_sikubert_vectors.py's own docstring: same rows, permuted
    type-to-row correspondence, identical shape/norm/parameter count, zero information."""
    rng = np.random.default_rng(seed)
    keys = sorted(rows)
    vals = [rows[k] for k in keys]
    perm = rng.permutation(len(vals))
    return {k: vals[perm[i]] for i, k in enumerate(keys)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tanuj437/SanskritBERT")
    ap.add_argument("--corpus", nargs="+", default=[VEDIC_TRAIN, UFAL_TRAIN],
                    help="leak-free CONTEXTUAL encoding corpus (default: sa train splits only)")
    ap.add_argument("--extra-lemmas", nargs="+", default=ALL_SPLITS,
                    help="every file whose LEMMA vocabulary must get a row (default: all sa splits)")
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-sent", type=int, default=0, help="cap on sentences encoded (0 = all)")
    ap.add_argument("--shuffle", action="store_true", help="write the matched CONTROL table")
    ap.add_argument("--from-npz", default=None,
                    help="permute this existing .npz instead of encoding anything (with --shuffle)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.from_npz:
        if not a.shuffle:
            raise SystemExit("--from-npz is only meaningful with --shuffle")
        d = np.load(a.from_npz, allow_pickle=True)
        keys_arr, vecs_arr = d["keys"], d["vectors"]     # ⚠ read ONCE: NpzFile re-decompresses the
        # whole member on every `d[...]` access (no caching), so indexing it inside a per-row loop
        # is O(n^2) in the number of rows -- silent at small scale, ~12k rows here took minutes.
        rows = {str(k): vecs_arr[i] for i, k in enumerate(keys_arr)}
        write_npz(a.out, shuffle_rows(rows, a.seed), vecs_arr.shape[1], normalize=False)
        print(f"wrote {a.out}: {len(rows)} keys x {vecs_arr.shape[1]}, permuted from {a.from_npz}")
        return

    import torch
    from transformers import AutoModel, BertTokenizer
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from sa_devanagari import to_devanagari

    tk = BertTokenizer.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()
    E = model.get_input_embeddings().weight.detach().cpu().numpy()
    unk = tk.unk_token_id

    vocab = lemma_vocab(a.extra_lemmas)
    print(f"lemma vocabulary across {a.extra_lemmas}: {len(vocab)} types", flush=True)

    sents = []
    for path in a.corpus:
        for forms, lemmas in read_conllu_tokens(path):
            sents.append((forms, lemmas))
            if a.max_sent and len(sents) >= a.max_sent:
                break
        if a.max_sent and len(sents) >= a.max_sent:
            break
    print(f"encoding {len(sents)} sentences from {a.corpus}", flush=True)

    acc, cnt = {}, collections.Counter()
    for i in range(0, len(sents), a.batch):
        chunk = sents[i:i + a.batch]
        # the model reads Devanagari; the LEMMA key stored below stays IAST (see module docstring)
        words_batch = [[to_devanagari(w) for w in forms] for forms, _ in chunk]
        enc = tk(words_batch, is_split_into_words=True, return_tensors="pt",
                 padding=True, truncation=True, max_length=256)
        wids = [enc.word_ids(j) for j in range(len(chunk))]
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            h = model(**enc).last_hidden_state.float().cpu().numpy()
        for j, (forms, lemmas) in enumerate(chunk):
            for pos, w in enumerate(wids[j]):
                if w is None or w >= len(lemmas):
                    continue
                lem = lemmas[w]
                if lem not in acc:
                    acc[lem] = np.zeros(h.shape[-1], dtype=np.float64)
                acc[lem] += h[j, pos]
                cnt[lem] += 1
        if (i // a.batch) % 50 == 0:
            print(f"  {i:6d}/{len(sents)} sentences, {len(acc)} lemma types", flush=True)
    print(f"lemmas with a contextual average: {len(acc)}", flush=True)

    base, fallback, dropped = {}, 0, 0
    for lem in sorted(vocab):
        if lem in acc and cnt[lem] > 0:
            base[lem] = (acc[lem] / cnt[lem]).astype(np.float32)
            continue
        ids = tk.convert_tokens_to_ids(tk.tokenize(to_devanagari(lem)))
        ids = [i for i in ids if i != unk]
        if not ids:
            dropped += 1
            continue
        base[lem] = E[ids].mean(axis=0).astype(np.float32)
        fallback += 1
    print(f"lemma rows: {len(base)}  ({fallback} from the input-embedding fallback, "
          f"{dropped} dropped as all-[UNK])", flush=True)

    M = np.stack([base[k] for k in sorted(base)])
    mu = M.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(M - mu, full_matrices=False)
    dim = min(a.dim, Vt.shape[0])
    var = float((S[:dim] ** 2).sum() / (S ** 2).sum())
    P = Vt[:dim]
    print(f"PCA {M.shape[1]} -> {dim}: {var:.1%} of variance retained", flush=True)
    red = {k: ((base[k] - mu[0]) @ P.T).astype(np.float32) for k in base}

    write_npz(a.out, red, dim)
    print(f"wrote {a.out}: {len(red)} keys x {dim}", flush=True)


if __name__ == "__main__":
    main()
