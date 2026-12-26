# Language notes: English, Indonesian, Korean

Extracted from `CLAUDE.md` so the main guide stays short — the same reason
`NEGATIVE-RESULTS.md` exists. Read this before touching the area it covers.

## English — TWO arms, one licence (`en_sud_ewt`, `en_sud_ewt_gum`)

`en_sud_ewt` (CC BY-SA 4.0, EWT only) is unchanged. `en_sud_ewt_gum` (**also CC BY-SA 4.0**, since
2026-08-17 — see below) adds the ten non-NonCommercial GUM genres — 340,324 train tokens, +66 % on
EWT. Built by `scripts/build_en_ewt_gum.sh` (steps `merge relabel fix verify filter corpus base`),
then the ordinary `train_morph → train_lemma → train_sud → package_sud` chain, which all take
`en_gum` as an arm name.

**Why two wheels — and why the licence stopped being the reason.** GUM's LICENSE says the treebank
is CC BY-NC-SA *and* that the NC comes from the individual sources; the second reading supports
filtering, the first offers the ANNOTATIONS under NC whatever the document — and annotations are
what a model absorbs. On the strict reading the merged wheel would be NC regardless of the filter,
so v0.2.0 shipped it that way and users chose. **Amir Zeldes settled it by email (2026-08-17): the
annotations are Georgetown's, under CC BY; the NC belongs only to the individual documents.** So
the filter is load-bearing, and the merged wheel is CC BY-SA 4.0 — SA from EWT and from the two
ShareAlike kept genres, not from GUM. What remains is CC BY **attribution**: cite GUM, link
<https://gucorpling.org/gum/>, credit the annotators, cite the text sources (`NOTICE.md`, and
`meta.json`'s `sources` inside the wheel). The two wheels now differ only in training data and
attribution surface, and en_gum is the stronger parser. ⚠ `NC_GENRES` in `build_en_ewt_gum.sh` is
now a LICENCE BOUNDARY, not a conservative default. **GUM's NC genres are FIVE** (essay, fiction,
letter, podcast, whow), not two.

**The relabel is free if the ORDER is right.** The original development corpus was EWT+GUM
concatenated, so `caches/relabel_cache*.jsonl` already holds every GUM decision — but the keys are
POSITIONAL (`path|sentence_index|token_id`). Relabel the unfiltered EWT-first concatenation, filter
the NC genres LAST: 34,461 targets at **zero** model calls. Filtering first shifts every later index
and throws away half the cache. `build_en_ewt_gum.sh` step 2 refuses to run if the dry run bills
anything. The Perseus XPOS trap does NOT apply — GUM's 46 tags are a strict subset of EWT's 49.

**`Reported` gold keys differently and that is what makes IT cheap** — `sent_id|comp_id`, not
positional — so `base_lang()` pointing en_gum at `caches/relabel_cache_reported_en.jsonl` makes the EWT
half free: of 565 residue decisions 394 hit, and all 171 misses were GUM. See `Reported` in
`docs/sud-misc-layer.md`; an arm name is not a language, and the two places that confused them
both failed silently.

**Apples-to-apples on the EWT-only test** (identical gold — the EWT half of the en_gum test is
byte-identical to it, 2077/2077 blocks; RAW end-to-end, not gold-preproc, so these are ~1.7 LAS
below the released figures in `metrics/release/metrics_release_en*.json` and are a comparison, not a headline):
LAS **79.63 → 80.26**, UAS 84.40 → 84.82, TAG 93.09 →
93.20, `comp:obl` F **+1.52**, `udep` +4.56; against LEMMA −0.12, MORPH −0.19, SENT F −0.41. Same
shape as Perseus for Latin — the extra treebank IMPROVES the original domain. ⚠ Single seed each and
init is unseeded, so read +0.63 as suggestive. Do NOT quote the arm's own dev LAS (0.8125) against
EWT's (0.7969): different dev sets.

Released metrics (en_gum, its own test): pos_acc 0.9464, lemma_acc 0.9615; MISC layer Subject
**77.95** (trained), Shared **58.15** (trained, mask ceiling 68.82), Reported **57.58** (RULE, v
trained 35.64), Idiom/InIdiom 79.81/79.11 — every ship decision the same as en's, but re-measured on
this arm rather than inherited, as `package_sud.sh` warns. This arm never had the `reparandum` gap:
no such label in its parser's inventory.

**0.3.0 (2026-10-28): a frozen TinyBERT base.** Those released figures are the 0.2.0 ones. 0.3.0 replaces the
`tok2vec` with a frozen TinyBERT-4L-312D (uncased; learned softmax mix of its five hidden states) concatenated with
the old 96-wide hash-embed CNN — the CNN has to stay, because an uncased encoder drops the capitalisation that
tagging needs (TinyBERT alone tagged 1.5 points worse). Raw end-to-end LAS 81.71 → 83.28 (the three seeds of the
base recipe were 81.71 / 81.76 / 81.91; the new arm has ONE), gold-preproc 82.90 → 84.98, gold-preproc sentence F
−1.6, raw +2.6. Fine-tuning the encoder lost (81.1–81.5) — `NEGATIVE-RESULTS.md`. Tag/POS/lemma/morph are
unchanged to the byte. `docs/release-notes.md` has the full table, the equivalence checks and the sizing.

**The morphologiser on the TinyBERT encoder (2026-12-26, `dist7tb`; built, not released).** "Unchanged to the byte"
was the problem: through 0.3.2 the morphologiser kept the freeze recipe's own 64-wide `HashEmbedCNN`, so the encoder
the parser reads never reached tagging. The 0.3.2 wheel tags 136 of the 4 433 gold test verbs as nouns (*will
diplomacy* work*?*, *the foundation mainly* invests *in…*), and in 70 of them the parse already treats the word as a
predicate. A morphologiser that LISTENS to the frozen `tok2vec` instead (`configs/config_en_gum_morph_tb_dist7.cfg`,
`Tok2VecListener` width 408, `tok2vec` annotating, `scripts/train_en_gum_morph_tb.sh`), three seeds each on dev, gold
tokens:

| dev | released recipe, seeds 0 / 1 / 2 | listener, seeds 0 / 1 / 2 |
|---|---|---|
| UPOS | 94.59 / 94.66 / 94.59 | **96.05 / 96.09 / 96.04** |
| FEATS | 89.42 / 89.57 / 89.40 | 89.80 / 89.81 / 89.79 |
| gold verbs tagged NOUN (of 4 696) | 182 / 144 / 160 | **68 / 68 / 70** |
| gold nouns tagged VERB (of 7 303) | 79 / 92 / 95 | 50 / 50 / 50 |

Seed 0 of the released recipe reproduces the shipped morphologiser exactly. Seed 1 of the listener (best on dev) is
`training_en_gum_morph_dist7tb`; the rest of the chain was rebuilt on it with
`RESUME=1 CORPUS_TAG=vnrulings7 CORPUS_SUFFIX=udep_resolved.agreefix SUD_SRC=assets_en_vnrulings7r/en_ewtgum-sud-%s.reported.agreefix.conllu bash scripts/build_en_gum_chain.sh dist7tb`
(base `training_en_gum_dist7tb` is a copy of `training_en_gum_dist7`; the script regenerates the hash-encoder morph
config, so `configs/config_en_gum_morph_dist7tb.cfg` was rewritten afterwards to the one actually trained). `tok2vec`,
`parser` and `lemmatizer` come out byte-identical to the 0.3.2 arm; the morphologiser, the conditioned XPOS tagger and
the trained MISC pipes differ. Whole arm `training_en_gum_sud_xw_dist7tb` against `training_en_gum_sud_xw_dist7`, test
scored once after the choice (`spacy evaluate`, rule tokeniser; `scripts/eval_en_gum_upos.py` for the confusions):

| test | 0.3.2 arm | `dist7tb` |
|---|---|---|
| XPOS | 94.42 | **95.33** |
| UPOS | 94.64 | **95.89** |
| FEATS | 89.52 | 90.20 |
| lemma / UAS / LAS / sentence F | 95.50 / 89.65 / 86.66 / 79.89 | identical |
| gold verbs tagged NOUN (of 4 433, gold tokens) | 136 | **70** |
| gold nouns tagged VERB (of 7 196) | 84 | 38 |
| Idiom / InIdiom F (rules) | 85.05 / 84.12 | 88.29 / 87.14 |
| Subject / Shared F (trained) | 78.25 / 64.90 | 78.43 / 65.50 |
| Reported F (rule, n = 42) | 64.79 | 64.79 |

No MISC ship decision reverses (dev agrees). Verbs tagged ADJ rise 33 → 44 while adjectives tagged VERB fall 62 → 45.
Single chain downstream of the morphologiser (seed 0), as for 0.3.2.

**"gonna" and "wanna" (2026-12-26, 0.3.4; built).** The *gon* errors in the gold-token counts above are the HARNESS, not the
model: spaCy's own exception splits *gonna* into *gon* + *na* with NORM *going* / *to*, the training reader
(`gold_preproc = false`) tokenises the raw text and so trains on that NORM, and `Doc(vocab, words=...)` drops it (standing
hazard 12, in English). Through the tokeniser all 13 test *gon* come out VERB / VBG / *go*. The real mismatch is *wanna*:
EWT and GUM split it into *wan* + *na* (24 in train/dev/test), spaCy has no exception for it, so it stayed one token (VERB /
MD / *wanna*). `scripts/add_en_reduced_forms.py` adds the exception (*wanna*, *Wanna*, *WANNA*; NORM *want* / *to*, as for
*gonna*) and a stock `attribute_ruler` (`en_reduced_forms`, after the lemmatiser) setting LEMMA *want*, since an exception
cannot set a lemma and the edit-tree lemmatiser says *wan*. Raw text, all three splits: the 48 gold *wan*/*na* tokens go
from 0 to 48 tokenised as gold, and all 48 then have the gold POS, XPOS, lemma, head and deprel. Only the 22 documents
containing *wanna* change; gold-token scores are identical, raw test LAS 86.661 → 86.671. *wanna-be* stays one token.
The other letter-only tokeniser mismatches (*its* for *it's*, *alot*, *e-mail*, abbreviations) are left: *its* is
ambiguous with the possessive.

## Indonesian

**FEATS bug (fixed).** `coarsen_id.py` hardcoded the merged token's FEATS to `_` (the same bug the
lemma column had), so `corpus_id_coarse_rl` had **0 %** non-empty FEATS despite ~42 % of source
tokens carrying real morphology — and `spacy train`'s own dev `MORPH_ACC` misleadingly read 100.00
(trivially correct against an all-empty gold). Fixed by using `rt.feats` (the `Tok` class already
carried it, `retokenize.py:29`, just never read); retrained to a real **`morph_acc` 0.909**.

**Lemma sentence-initial-casing fix.** The `trainable_lemmatizer` mis-lemmatised sentence-initial
capitalised **hyphenated** forms (`Anggota-anggota` → itself instead of `anggota`) even when the
capitalised instance was in training. Edit trees are literal-content substitutions, so a capitalised
token and its lowercase counterpart get two **different** trees, and sentence-initial capitalisation
makes the capitalised tree a near-singleton the classifier can't learn to select — the correct tree
already existed in the model (`trees.apply` gives the right answer); the classifier just doesn't
predict it. Plain capitalised words are unaffected (they share trees with hundreds of other simple
downcasings). Fixed by **`id_lemma_case_fix`** (appended after the lemmatizer like `clause_parser`):
overrides from a `FORM.lower()`→`LEMMA` table (`build_id_lemma_lut.py`, hyphenated forms only, 398
entries embedded as a dict literal), but **only** when the prediction equals the raw surface form and
the token is simple initial-cap — so it never touches an already-correct prediction.
Noticed but **not fixed** (pre-existing): the raw tokeniser inconsistently splits some capitalised
hyphenated reduplications (`Argumen-argumen` → 3 tokens) that lowercase forms tokenise as one.

## Korean

**Korean has its own file now: `docs/korean.md`.** The eojeol tokenisation, the 34.5 % of test
tokens that are unseen strings, the analyser channel that reaches their stems, and the word-order
augmenter all live there. What stays here is the one thing that reads as a metric and is not:

The eojeol arm reads the original `assets_ko/SUD_Korean-GSD`, whose FEATS is 4.7 % populated — so its
`morph_acc` 95.36 is ~the base rate for predicting empty and says nothing (`morph_micro_r` 0.15 is
the honest figure). POS 83.05 / lemma 78.30 are real.

