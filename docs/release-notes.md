# Release notes — what changed in each wheel, and when

Wheels are published on the [GitHub Releases](https://github.com/skalyan91/sud-spacy-parsers/releases)
page, not in git. This page records what users actually have; how the release is *built and verified*
is [`packaging-and-release.md`](packaging-and-release.md).

## The versioning rule, and why `pip install -U` is not enough

**The 0.2.0 set is re-clobbered in place as layers land.** A wheel can be rebuilt and re-uploaded at
the same version, so `pip install -U` will **not** pull the new copy — the version is unchanged, and
pip has nothing to compare. Use `--force-reinstall` when a note below says a wheel was re-clobbered.

Four wheels took a version bump instead of a clobber (ja, ko, la, sa at **0.3.0**) because their
changes were large enough that silently leaving old copies installed would have been wrong.

The asset list, with the upload times that reveal a clobber, is one command:

```bash
gh release view v0.3.0 --json assets -q '.assets[] | "\(.name)  \(.updatedAt)"'
```

⚠ **Re-derive this page rather than trusting it.** It goes stale faster than anything else in the
repo — sa shipped 0.3.0 within a day of it last being written.

## Built, not released

**`sa` 0.5.0 and 0.6.0** (local builds, 2026-12-20) were never released; 0.7.0 below supersedes both. The 0.6.0 wheel is kept at
`build_sud/sa_0.6.0_local/` (`SA_BASE=training_sa_rl4m_ev_s0_graft` rebuilds it).

## Current state

| release | wheels |
|---|---|
| [`v0.3.0`](https://github.com/skalyan91/sud-spacy-parsers/releases/tag/v0.3.0) | `ja` `ko` `la` `sa` at 0.3.0; `ta` `te` new at 0.1.0; `en_gum` 0.3.0 uploaded 2026-10-28 01:26 UTC, sha256 `b9bf07c9…4b6b8`, re-verified by downloading the asset (entry below) |
| [`v0.2.0`](https://github.com/skalyan91/sud-spacy-parsers/releases/tag/v0.2.0) | `en` `en_gum` `ar` `fa` `id` `zh` `yue` `lzh` at 0.2.0 |
| [`vectors-v0.1.0`](https://github.com/skalyan91/sud-spacy-parsers/releases/tag/vectors-v0.1.0) | 13 aligned cross-lingual 128d vector assets — see [`aligned-vectors.md`](aligned-vectors.md) |

## Change log

### 2026-12-26 — `en_gum` 0.3.4 ("wanna" split as the treebanks split it) — UPLOADED 2026-12-26 (`en-v0.3.4`, asset hash re-verified after download)

`en_sud_ewt_gum-0.3.4`, 80.34 MB, sha256 `dc26033b…2dc2444`. 0.3.3 plus `scripts/add_en_reduced_forms.py`, applied by
`package_sud.sh` (`EN_GUM_REDUCED=0` rebuilds 0.3.3): tokenizer special cases *wanna* → *wan* + *na* and an `attribute_ruler`
`en_reduced_forms` giving *wan* the lemma *want*; no custom code, every weight unchanged. Installed wheel (clean venv, no torch):
raw text over train/dev/test, the 48 gold *wan*/*na* tokens 0 → 48 tokenised as gold, all 48 then right on POS, XPOS, lemma, head
and deprel; of 2 633 raw documents only the 22 containing *wanna* change; test gold-preproc identical, raw LAS 86.661 → 86.671.
`docs/languages.md` also corrects the 0.3.3 note: *gon* is tagged right through the tokeniser, and the errors were the gold-token harness. After upload: the
downloaded asset has the same sha256, and an install from the public URL (no torch) reproduces the local raw output on all three splits
exactly. The release metric files now hold 0.3.4 (gold-preproc unchanged; raw LAS 86.67). The 0.3.3 release notes on GitHub were
corrected the same day: they had repeated the wrong claim about *gon*.

### 2026-12-26 — `en_gum` 0.3.3 (morphologiser listens to the frozen TinyBERT encoder) — UPLOADED 2026-12-26 (`en-v0.3.3`, asset hash re-verified after download)

`en_sud_ewt_gum-0.3.3`, **80.34 MB** (0.3.2: 81.27), sha256 `3636ee27…f0e8d4e`. Same base, parser and lemmatiser as 0.3.2 (`tok2vec`, `parser`,
`lemmatizer` byte-identical in the arm); the morphologiser reads the frozen TinyBERT + hash `tok2vec` through a listener instead of its own
64-wide hash CNN, and the conditioned XPOS tagger and the trained MISC pipes were retrained on top (`training_en_gum_sud_xw_dist7tb`;
`docs/languages.md` has the three-seed dev table, the recipe and the test comparison). Build: `bash scripts/package_sud.sh en_gum` (default now
`training_en_gum_sud_xw_dist7tb`, 0.3.3; `EN_GUM_BASE=training_en_gum_sud_xw_dist7` rebuilds 0.3.2).

Installed wheel (clean venv, no torch, loaded by name from outside the repo), test, gold tokens, 43 403 tokens: UPOS **96.03** (0.3.2 wheel 94.68),
XPOS 95.28, LAS 86.91 (unchanged), gold verbs tagged NOUN **70** of 4 433 (0.3.2: 136). Parity against the torch arm: **0** differences in POS, tag,
morph, lemma, head, deprel or sentence start. Peak RSS 341 MB after one two-sentence call. After upload: the downloaded asset hashes to the same sha256, and an install from the
public URL into a fresh venv (no torch) reproduces the figures above token for token. `metrics/release/metrics_release_en_gum{,_raw}.json`
now hold this wheel on the vnrulings7 test (gold-preproc UAS 91.46 / LAS 88.41 / `comp:obl` F 80.36; raw 89.65 / 86.66 / 80.33);
the parse is the 0.3.2 one, so those figures describe 0.3.2's parse too, and the files had still held 0.3.0 on the vnrulings6 test.

### 2026-12-21 — `sa` 0.7.0 (separate BiLSTM tagger, clause-boundary classifier, competing heads + valency; the parser reads the dandas) — UPLOADED 2026-12-21 (`sa-v0.7.0`)

Every component before and including `parser` except `tok2vec`, `tagger`, `morphologizer` and `lemmatizer` is new: `sa_tagger`
and `sa_clause_bounds` (numpy, no torch; `scripts/sa_tagger.py`) and the arc-factored parser retrained on the current labels
(`iti` over the whole quotation), joined sentences, the editorial marks and the tagger's readings. Asset sha256
`fccbe2c4…40ac1`, 74 MB. Against the local 0.6.0 on the Vedic test: raw text with dandas LAS 50.18 -> **57.33**, without
52.23 -> **56.24**, runs of five without dandas 44.88 -> **52.49**; `Reported` F 65.0 -> 85.3, `Idiom` F 63.1 -> 76.4.
⚠ **Classical prose is worse:** UFAL (1 843 tokens) LAS 52.41 -> 51.49, UPOS 74.6 -> 70.9; released anyway by user decision.
Long texts are about 4x slower and peak RSS about 90 MB higher. Details: [`sanskrit.md`](sanskrit.md), "Packaging the current best".
Verified after upload: the downloaded asset hashes to the build (`fccbe2c4…40ac1`, 73 856 858 bytes); installed from the release URL
into a clean venv with no torch, run from an unrelated directory; `metrics/release/metrics_release_sa.json` is that install on the
1 843-token UFAL set (spaCy scorer: UAS 65.7, LAS 49.1, `comp:obl` F 27.3, against 68.6 / 48.5 / 24.4 for the 0.3.0 file it replaces).


### 2026-10-29 — `zh` 0.3.0 (frozen minirbt-h288 encoder fed simplified characters; parser retrained on it) — UPLOADED 2026-10-29 (`zh-v0.3.0`)

`zh_sud_gsd-0.3.0`, **42.1 MB** as SHIPPED (0.2.0: 15.1), sha256 `6fbd2464…`, published on tag `zh-v0.3.0` (float32 thinc models; the 31.3 MB float16-thinc build, sha256 `bf4ebb8c…26e63`, was built and verified but not shipped because its 50-document peak RSS is ~65 MB higher, cause unfound). `tok2vec` is a frozen **hfl/minirbt-h288** (6L-288D, Apache-2.0; licence and notice in
`NOTICE/`) beside the old hash-embed CNN, with the encoder weights stored as float16 and its 21 128 x 288 word matrix as int8 (and every thinc model, below, as float16); the numpy forward pass is sealed in
`tok2vec/model` (no torch). **The encoder reads SIMPLIFIED forms** of the traditional text through a sealed one-to-one character map (3 751 characters,
`models/t2s_charmap.json`): minirbt on the traditional text LOST 0.9 LAS against the 0.2.0 arm (68.08 vs 69.01), and the same arm with the map gained +1.7 (70.73) —
vocabulary coverage was not the cause (0.12 % of words have an unknown piece either way), so the likely cause is that it learned the traditional forms of the 26 % of
characters that differ far less well (not tested directly). The hash CNN still reads the original text. The config records the map's size (`char_map_size`) and the loader
REFUSES weights whose sealed map differs (hazard 8): a lost map would otherwise load and quietly feed the encoder traditional text.

**What changed against the downloaded 0.2.0 asset** (hashed file by file): `tok2vec/model`, `parser/model`, `config.cfg`, `meta.json`, `README.md`; new `tok2vec_tag/` (the
0.2.0 encoder, byte-identical to the old `tok2vec/model`, kept because the XPOS tagger LISTENS to it), `NOTICE/` and the bundled `sud_tinybert_infer.py`. Byte-identical:
tagger, morphologiser, lemmatiser, the segmenter (`model.bin`, jieba dictionary, lexicon), `vocab/`, the vendored jieba tree. Pipeline
`[tok2vec, parser, tok2vec_tag, morphologizer, lemmatizer, tagger, zh_script]` (the order matters: a listener reads whichever encoder ran last).

| zh test, single seed (parser hidden layer 256 vs 128: encoder and width not separated) | 0.2.0 | 0.3.0 |
|---|---|---|
| gold-preproc UAS / LAS | 73.82 / 69.01 | **74.88 / 70.76** |
| raw end-to-end UAS / LAS (installed wheel) | 66.74 / 62.33 | **69.20 / 65.71** |
| raw SENTS_F | 97.60 | 98.11 |
| gold-preproc SENTS_F (over-splitting only, hazard 11) | 99.10 | 97.03 |
| raw tokenisation P / R / F | 92.18 / 91.75 / 91.96 | identical (segmenter byte-identical) |
| tag / pos / morph / lemma acc, gp | 91.12 / 89.61 / 96.69 / 99.88 | identical |

- **Storage costs nothing measurable**: float32 build gp 74.87 / 70.73, raw 69.25 / 65.77; the shipped fp16 + int8 build 74.88 / 70.76, raw 69.20 / 65.71. The float32 numpy twin
  matches the torch arm on all 12 010 test tokens (0 head, 0 label, 0 sentence-start differences); the shipped storage differs on 33 heads and 25 labels (0.27 % / 0.21 %).
- **float16 thinc models (`ZH_FP16_THINC`, default `off` = the shipped build; `all` builds the unshipped small one; 42.1 -> 31.3 MB zipped, 48.4 -> 37.3 unpacked).** The two hash-embed CNNs, the parser,
  morphologiser, lemmatiser and tagger are re-stored as float16 by `scripts/store_thinc_fp16.py`; compute stays float32 (the loader upcasts before thinc sees an array). The
  `model` file becomes a CONTAINER that declares the dtype of every array leaf, and `[nlp] after_pipeline_creation = sud.fp16_thinc_storage.v1` (bundled in
  `sud_tinybert_infer.py`) makes each model read it through that check: the loader refuses an unknown format or dtype, a leaf declared but absent or present but undeclared, an array whose
  dtype contradicts its declaration, and a bare float16 file with no declaration (11 hand-made bad files, all refused; plain thinc `from_bytes` refuses a container too). Worst
  rounding error 1.8e-3 (parser). Installed wheel vs the float32-thinc build: gp 74.90 / 70.78 (74.88 / 70.76), raw 69.22 / 65.73 (69.20 / 65.71), every other score identical to two
  decimals; token disagreements 5 heads, 2 labels, 1 morph in 12 010 gp tokens and 2 heads, 1 tag, 1 morph in 11 954 raw tokens (3 documents each); by component fp16 alone moves at most 3
  tokens. site-packages 187 -> 176 MB. int8 for the six transformer layers (11.7 MB fp16) was NOT built: the wheel is already under the 35 MB target.
- **The gp SENTS_F fall (99.10 to 97.03) is the harness, not the model**: gold-preproc splits every document into one sentence per example, so it can only see over-splitting, and
  the raw end-to-end run, where sentence starts must be found, goes UP (97.60 to 98.11). Two sentences typed at the installed wheel come back as two, in both scripts, and simplified
  input comes back simplified.
- **COST (load average 1.3-1.8, installed wheel, clean venv, no torch, run from /tmp, alternating runs):** site-packages 176 MB (0.2.0: 158; budget 250). RSS after load 289 MB
  (0.2.0: 192; float32-thinc 0.3.0: 274). Peak RSS over the 50 test documents **558-562 MB** (float32-thinc 0.3.0: 493-497; 0.2.0: 379); the cause of the extra ~65 MB over the
  float32-thinc build is NOT found (deterministic over six alternating runs; no single component carries it, and stage-subset peaks are non-monotonic in both builds, which looks like
  allocator behaviour, not weights). One 12 000-character call **637-640 MB** for both 0.3.0 builds (0.2.0: 457). Single sentence (23 characters) p50 **5.5 ms** for both (0.2.0:
  2.1-2.4), cold `spacy.load` 0.31 s (0.2.0: 0.32). The earlier "15-24 ms / 5-8x slower" was measured under ambient load: on a quiet machine 0.3.0 is about 2.5x slower than 0.2.0.
- **Licence**: the minirbt LICENSE in the iflytek/MiniRBT repository is Apache-2.0 and the Hub card says `apache-2.0`; the repository does not document the encoder's pre-training corpus
  (not verified here, and not in the wheel).
- **Config**: the packaged config no longer carries `[initialize.tokenizer]` (host paths into the superseded pkuseg arm; read only by `nlp.initialize()`); the 0.2.0 config had it, and the
  HOST-PATH guard in `pkg()` (hazard 4) refused the arm for it until it was dropped in the zh branch.

Build: `bash scripts/package_sud.sh zh` (defaults now name `training_zh_trad_graft_v020`, the UNZIPPED 0.2.0 asset, as `ZH_BASE` — the old default named a pre-graft arm the XPOS guard
refuses — and `training_zh_bert_t2s_h256_full_s0/model-best`, version 0.3.0; `ZH_BERT=0 VERSION=0.2.0` rebuilds the previous generation; `ZH_FP16` / `ZH_INT8_WORD` as for lzh; `ZH_FP16_THINC` = off (default) | all | a component list).
`v0.3.0` already exists with no zh asset (zh 0.2.0 lives on `v0.2.0`); the upload tag is for you to choose — the script prints `v0.3.0`.

### 2026-11-01 — `en_gum` 0.3.2 (parser distilled from a fine-tuned bert-base-uncased teacher; vnrulings7 corpus) — UPLOADED 2026-12-19 (`en-v0.3.2`, asset hash re-verified after download)

`en_sud_ewt_gum-0.3.2`, **81.27 MB** (0.3.1: 80.9), sha256 `eef2cd77…229290`. Supersedes 0.3.1 (uploaded 2026-10-29 on `en-ko-v0.3.1`, the rollback). Rebuilt 2026-12-19 from the
2026-11-01 build (`73e8778f…d6d31`) to add `NOTICE/Distillation-NOTICE.txt`, the new repository URL and the new author (Siva Kalyan; a same-day re-clobber of `1843b71a…b3349f`); every weight and code file is byte-identical to that build. Same frozen
TinyBERT-4L-312D + hash CNN + parser width 256; `parser` (and the learned layer mix in `tok2vec`) trained on gold plus 12 035 documents of C4 web text labelled by a
fine-tuned `google-bert/bert-base-uncased` teacher (`training_en_distill/dist_s1`, the best of three on dev), over the **vnrulings7** corpus (manner-motion rulings and
the verb-agreement fix). The morphologiser, lemmatiser, XPOS tagger and MISC pipes were retrained on that base by `CORPUS_TAG=vnrulings7 CORPUS_SUFFIX=udep_resolved.agreefix
SUD_SRC=assets_en_vnrulings7r/en_ewtgum-sud-%s.reported.agreefix.conllu bash scripts/build_en_gum_chain.sh dist7`; `scripts/graft_reported_misc.py` put the `Reported` key
back onto the agreefix files (they descend from the plain files, which lack it). Build: `bash scripts/package_sud.sh en_gum` (default now `training_en_gum_sud_xw_dist7`, 0.3.2).

Distillation experiment (`training_en_distill/`, `distill/en/`), three seeds each, test, gold tokens: baseline LAS **84.10** (84.27 / 83.79 / 84.24), distilled **87.00**
(86.96 / 87.11 / 86.93), **+2.90**, every distilled seed above every baseline seed; raw 83.76 → 86.59; teacher 89.00. Pre-registered rule (+1.0 and no overlap) met.
Both arms trained 40 000 steps with a schedule that reaches zero there, selected on dev LAS alone, so the baseline is **not** a reproduction of 0.3.1 and the
figures are **not comparable with 83.66 / 85.65** (different corpus, different budget).

Installed wheel (clean venv, no torch, run from `/tmp`, 302 whole test documents): LAS **86.91**, UAS 89.65, SENTS_F 79.50 on gold tokens; raw text 86.38 / 89.07 / 79.89
on the 146 documents whose rule tokenisation matches gold (a subset, not the whole set). Parity against the torch pipeline, 150 documents / 19 044 tokens: **0** differences in
head, deprel, tag, POS, lemma, morph, sentence start; `check_tinybert_equiv.py` max |torch − numpy| 3.0e-6 (its token count of 250 differing is the MISC pipes only: the torch
arm has the trained `sud_reported`, the wheel ships the rule). Peak RSS 364 MB on a two-sentence call.

MISC layer re-measured (hazard 5), `eval_misc_en_gum.py --rules`, on the **vnrulings7 gold**: Subject trained F 78.25 (rule 64.51), Shared trained 64.90 (rule 57.69),
Reported rule 64.79 on n = 42, Idiom 85.05, InIdiom 84.12. The 0.3.1 figures (78.85 / 64.58 / 64.79 / 80.00 / 79.48) were on vnrulings6 gold, so the comparison is indicative
only; no ship decision reverses (trained still beats rule for Subject and Shared).

**Caveats.** Single chain (seed 0 of the downstream pipes); the parser seed was chosen on dev. Silver text is dropped for the placeholder `dep` label (2 965 of 15 000
documents), biasing it towards easier text. Sentence F lags the teacher's (79.4 against 83.6). The teacher's pre-training includes Wikipedia, which overlaps GUM genres, so
the teacher's own 89.00 may be slightly optimistic (the student comparison is clean). **Licence: the wheel carries no silver text, only weights trained on it; the silver is C4
(ODC-BY plus Common Crawl terms) and bert-base-uncased is Apache-2.0: both are attributed in `NOTICE/Distillation-NOTICE.txt` (source: `third_party/en_distill/`) and in the `sources` of the meta.** Against the DOWNLOADED 0.3.0 asset: only `lemmatizer` and `tokenizer` are byte-identical; `tok2vec`, `parser`, `morphologizer` (label cfg too), `tagger`, `sud_subject`,
`sud_shared`, `vocab/strings.json`, `config.cfg`, `meta.json`, `README.md` and `sud_tinybert_infer.py` differ. The morphologiser and tagger differ because the corpus changed (vnrulings7), unlike
0.3.1, which left them identical.

### 2026-10-31 — `lzh` 0.3.7 (parser distilled from a fine-tuned 12L SikuBERT teacher; pause-period data fix) — UPLOADED 2026-11-01 (`v0.3.7`, asset hash re-verified after download)

`lzh_sud_kyoto-0.3.7`, **45.97 MB** (0.3.6: 45.97), sha256 `171d4095…90282`. Supersedes 0.3.6 (uploaded 2026-10-29 on `v0.3.6`). Same
encoder, storage (float16 student, int8 word matrix) and pipeline order as 0.3.6; what changed is how the parser was trained.

**Method.** (1) *Teacher*: the same transition-parser recipe over the FULL 12L-768D SikuBERT, fine-tuned (`training_lzh_teacher_ft`; test LAS 82.39
under the student's scoring, +5.3 over the student's 77.12; the frozen-encoder teacher scored 79.20 under `spacy evaluate`, which under-scores multi-character tokens, so
that number is not comparable). The teacher was trained a second time from its best checkpoint with a constant low rate and showed no further gain (dev 82.00, test
81.07 under `spacy evaluate`). (2) *Silver text*: 76 610 sentences (1.26 M tokens, 7 661 ten-sentence documents) of punctuated kanripo prose (KR1-KR5; Buddhist
volumes excluded), none sharing a 10-character run with any Kyoto train/dev/test sentence, tokenised by the RELEASED segmenter
(`scripts/build_lzh_silver.py`). Over half the raw punctuated text used 。 as a clause pause (0.17 pause marks per final mark against 1.19 in the
gold) and was dropped by a window-level filter: left in, the teacher would have taught the student to parse clause fragments as sentences. (3) The teacher parsed
the silver (`scripts/teacher_label_lzh.py`; 132 265 sentences, split at commas as the Kyoto convention does). (4) *Students*: gold + silver against gold
only, three seeds each, same recipe and budget (`scripts/run_lzh_distill.sh`, scored by `scripts/score_bare_lzh.py`). The gold is the **pause-period-rewritten corpus**
(`corpus_lzh_trad_pf`, `scripts/pausefix_lzh.py`): 。 that act as pauses are commas, so the parser breaks a sentence at every final mark by itself.

**Bare parser, test set, gold tokens (UAS / LAS / SENTS_F), three seeds each**

| | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| gold only (20k-step schedule) | 82.51 / 77.33 / 83.25 | 82.57 / 77.52 / 83.39 | 82.71 / 77.58 / 83.97 | 82.60 / **77.48** / 83.54 |
| gold + silver (20k) | 84.34 / 79.58 / 84.67 | 84.26 / 79.41 / 84.22 | 84.27 / 79.51 / 84.75 | 84.29 / **79.50** / 84.55 |
| gold only (40k schedule) | 82.40 / 77.32 / 83.05 | 82.39 / 77.12 / 83.22 | 82.15 / 76.82 / 83.61 | 82.31 / **77.09** / 83.29 |
| gold + silver (40k) | 84.37 / 79.55 / 84.92 | 84.23 / 79.44 / 84.53 | 84.33 / 79.65 / 84.24 | 84.31 / **79.55** / 84.56 |

The decision rule was fixed in advance (distilled mean minus baseline mean at least +1.0 with every distilled seed above every baseline seed): **+2.02** on the
first schedule, **+2.46** on the second; seed spread 0.25 / 0.17 and 0.50 / 0.21. The student's learning rate (`warmup_linear`) reaches zero at its `total_steps`
(20 000 in the config), so the first run's `max_steps 40000` trained nothing after step 20 000; the rerun with `total_steps 40000` moved the distilled arm by +0.05
and the baseline by -0.39, so the schedule did not understate the gain. `scripts/run_lzh_distill.sh` now takes `TOTAL_STEPS`. **Shipped arm: seed 2 of the first
run (`training_lzh_distill/dist_s2`), chosen on DEV LAS (78.86; seeds 0 and 1: 78.35, 78.19), not on test.**

**Measured on the INSTALLED wheels** (clean venv without torch, neutral working directory, 457 test documents, whole documents, gold tokens; `score_wheel.py` in
the session scratchpad reproduces 0.3.5's 78.09 / 73.50 / 53.60 exactly and 0.3.6's within 0.02):

| whole wheel, gold tokens (UAS / LAS / SENTS_F) | 0.3.5 | 0.3.6 (unreleased) | **0.3.7** |
|---|---|---|---|
| original test corpus | 78.09 / 73.50 / 53.60 | 79.81 / 75.41 / 53.87 | **81.02 / 77.10** / 52.45 |
| pause-period-rewritten test corpus | 78.05 / 73.48 / 56.16 | 79.91 / 75.49 / 56.31 | **81.52 / 77.55 / 57.49** |
| raw text, docs the tokeniser leaves unchanged (n = 415) | 77.07 / 72.55 / 52.39 | 78.87 / 74.54 / 52.79 | **80.05 / 76.16 / 51.40** |

LAS +3.60 over the live wheel and +1.69 over 0.3.6 on the original corpus. SENTS_F falls 1.4 on the ORIGINAL corpus (and rises 1.3 on the rewritten one): the parser
no longer breaks at the pause-period full stops the original gold treats as mid-sentence, which is the convention the data fix chose (assume a user
writes 。 only at the end of a sentence). Every other file is byte-identical to the downloaded 0.3.5 asset except `parser/model`, `parser/moves`, `tok2vec/model`,
`config.cfg`, `meta.json`, `README.md`, the version metadata, `__init__.py` (the encoder import), and the files 0.3.6 added (`tok2vec_tag/`, `NOTICE/`,
`sud_tinybert_infer.py`): 40 of 51 files identical, none missing (checked with `RECORD`, after `clause_parser.py` was put back to HEAD's copy with
`scripts/repack_wheel_file.py`; the working tree holds an unrelated edit).

**Equivalence (numpy against torch).** `check_tinybert_equiv.py`: max |difference| 4.9e-2 on the worst document, 77 of 38 512 tokens (0.2 %) analysed
differently. That is the float16 + int8 storage, not a bug: 0.3.6 shipped the same trade (139 of 34 309 raw heads).

**Parse-reading pipes re-measured (hazard 5), installed model directories, test split, gold tokens.** `Subject` rule F 80.00 on both (the rule is
unchanged); the trained pipe 69.23 → 75.15, still below the rule, so the rule ships. `Shared`: the rule 46.53 → 51.76 and the candidate mask's reach
57.66 → 61.79 % of gold; **the morphologiser and trained-pipe rows read 0.00 for both versions in this harness (`EVAL_LEMMA_ARM` pointing at a packaged
directory), so the trained-pipe figure behind 0.3.6's decision was NOT re-measured**. `Idiom`/`InIdiom` F **57.03 → 52.21** (P 98.65 → 97.01, R 40.11 → 35.71, 182 gold
tokens): a measured cost on the layer, because the rule is a conjunction of parse-dependent conditions and the new parser's trees differ; not investigated.

**Caveats.** The teacher was fine-tuned from SikuBERT, whose pre-training text overlaps the treebank's source works, so the teacher's own accuracy is an upper bound; the
student comparison is clean (same encoder, recipe, gold; the only difference is the added labelled text), and no silver sentence shares a 10-character run with the
test set. The gain is measured on Kyoto-style prose; text from outside those works has not been tested. Raw-text figures cover 415 of 457 documents. The 異體字
re-spelling of the other 42 is not reproduced here.

**Licences.** The teacher's weights are NOT shipped; only the student (unchanged from 0.3.6, Apache-2.0 SikuBERT notice in `NOTICE/`). The silver text is kanripo
(KR1-KR5); as for the student's distillation corpus, the individual texts carry no licence file and `NOTICE.md` records the Kanseki Repository as CC BY-SA 4.0. The
weights are a statistical derivative of text labelled by the teacher, not a copy. Not verified: the terms of the Siku Quanshu transcription SikuBERT was trained on.

Build: `bash scripts/package_sud.sh lzh` (defaults now name `training_lzh_distill/dist_s2/model-best` and version 0.3.7); then
`git show HEAD:scripts/clause_parser.py > /tmp/cp.py && python scripts/repack_wheel_file.py <wheel> lzh_sud_kyoto/clause_parser.py /tmp/cp.py`
while the working tree holds that unrelated edit. Records of the experiments: `training_lzh_distill/` (20k schedule), `training_lzh_distill_long/` (40k), `distill/`.

### 2026-10-29 — `lzh` 0.3.6 (frozen SikuBERT-distilled encoder; parser retrained on it) — UPLOADED 2026-10-29 (`v0.3.6`) — SUPERSEDED BY 0.3.7

`lzh_sud_kyoto-0.3.6`, **46.0 MB** with the student's weights stored as float16 and its word-embedding matrix as int8 (0.3.5: 19.5; the float16-only build was 55.9 MB, sha256 `79ff19cc…9205e`, kept in `build_sud/lzh_fp16/`; the float32 build 82.1 MB, sha256 `a9d453c2…a02526`, in `build_sud/lzh_float32/`), sha256 `c33d20dcc1adc7a0e244a446ab7b3a95e3e476926cccdc7b1c94d5128b92e005`. **Single seed**, and the
parser's hidden layer is 256 against 128 (the 128-wide student arm scored LAS 78.41 on the same bare-parser test, so the
width is worth about 0.2 and the encoder about 2). `tok2vec` is a frozen **4L-312D student distilled from SikuBERT**
(`models/siku_4l312_final`, 186.7 M tokens of kanripo with the Kyoto dev/test sentences removed) beside the previous
96-wide hash CNN, numpy at inference, no torch (`sud.TinyBertPlusHashNumpy.v1`, `scripts/sud_tinybert_infer.py`).

**What changed, by file** (diffed against the DOWNLOADED v0.3.5 asset): `parser/model`, `tok2vec/model`, `config.cfg`,
`meta.json`, `README.md`, new `tok2vec_tag/{cfg,model}` and `NOTICE/`, new bundled `sud_tinybert_infer.py` (+ one import in
`__init__.py`). **Every other file is byte-identical**: tagger, morphologiser, `sud_shared`, tokeniser and segmenter,
vocab and vectors, lemma table, `sent_join` and its glue, `parser/moves` and `cfg`. `clause_parser.py` is the committed
copy (the working tree held an unrelated edit; `scripts/repack_wheel_file.py` put HEAD's back).

**Why there are two encoders.** The multi-field tagger is a `Tok2VecListener` on the shared `tok2vec`; replacing that
encoder would have handed the tagger one it never saw. The old encoder stays as `tok2vec_tag` and only the tagger listens
to it. At inference a listener reads `doc.tensor`, which is whatever tok2vec ran **last**, so the order is
`[tok2vec, parser, tok2vec_tag, morphologizer, tagger, …]` (the first draft ran both tok2vecs first and the parser read
the 96-wide tensor: shape error, caught by scoring the assembled directory). `doc.tensor` after a call is therefore the
old 96-wide tensor, as before. `scripts/swap_lzh_siku_encoder.py` does the surgery and asserts the listener map.

**Measured on the INSTALLED wheel** (clean venv, no torch, run from a directory unrelated to the repo; 457 test docs):

| | 0.3.5 | 0.3.6 |
|---|---|---|
| bare parser, gold tokens (UAS / LAS / sentence F) | 80.84 / 76.34 / 80.41 | **82.85 / 78.60 / 81.91** |
| bare parser, unseen slice LAS (89.5 % of sentences) | 74.90 | **77.12** |
| whole wheel, gold tokens (UAS / LAS / SENTS_F) | 78.09 / 73.50 / 53.60 | **79.82 / 75.43 / 53.94** |
| whole wheel, unseen slice / leaked slice LAS | 71.43 / 71.27 | **73.24 / 74.11** |
| whole wheel, raw text (UAS / LAS / SENTS_F), token F 98.26 both | 76.82 / 72.28 / 53.48 | **78.58 / 74.24 / 53.76** |
| UPOS / XPOS accuracy | 88.64 / 92.71 | 88.64 / 92.71 |

The raw row re-spells the 42 test documents the 異體字 map rewrites (from `token._.lzh_src`) so they align; the
0.3.5 notes' 69.08 LAS was not reproduced by this harness (72.28), so compare the two columns, not the old figure. The
whole-wheel rows sit below the bare parser because `sent_join` joins clauses the gold keeps apart (a convention cost,
the same in both columns).

**Parse-reading pipes re-measured (hazard 5); no ship decision reverses.** `Subject` ships the RULE: F 79.55 → 76.30
(n = 87) against the trained pipe's 68.42, which does not read the parse. `Shared` ships TRAINED: F 58.23 → 57.43
(P 71.08 → 73.05, R 49.31 → 47.32) against the rule's 50.12 → 47.60 and the morphologiser's 46.28; the candidate mask
reaches 61.41 → 61.56 % of gold. `Idiom`/`InIdiom` rule F 58.46 → 61.07 (P 97.44 → 100.0). `lzh_upos_rules` moves
nothing measurable (UPOS identical to two decimals).

**Equivalence.** `tok2vec` torch vs numpy: max |difference| 4.3e-6 over 467 documents; the assembled pipelines agree on
all 38 512 tokens (head, label, tag, POS, lemma, morph, sentence start, MISC). The numpy WordPiece reproduces the HF
tokenizer on 85 761 words (every vocabulary entry with and without `##`, 60 000 random CJK/Latin/Hangul/control strings,
the kanripo corpus's own words): `scripts/check_wordpiece_parity.py`. It found one real difference, now fixed in
`sud_tinybert_infer.py`: word-final capital sigma (Python `str.lower()` gives `ς`, HF `σ`); the en 0.3.1 and ko 0.3.1
wheels already built carry the old code, which differs only on a Greek capital Σ at the end of a word.

**Cost.** Wheel 19.5 → 82.1 MB (the 29 791 × 312 float32 embedding matrix and four layers are 62 MB of it; fp16 would
roughly halve that and break the 4e-6 match). Peak RSS over the 457 test documents 174 → 382 MB; one 32-character
sentence 4.4 → 8.7 ms; cold `spacy.load` 0.07 → 0.10 s. A single 12 800-character call peaks at 1 036 MB (0.3.5: 751 MB):
past a 512 MB function for book-length input, as 0.3.5 already was.

**Licences.** SikuBERT is Apache-2.0 in its repository's `LICENSE` file and on its model card; the student is a modified
work, so the licence text and a notice stating the change travel in the wheel (`NOTICE/`, from `third_party/sikubert/`).
Not verified: the licence of the individual kanripo texts the student was distilled on (9 355 repositories, none with a
licence file; `NOTICE.md` records the Kanseki Repository as CC BY-SA 4.0, and the weights are a statistical derivative
of that text, not a copy), and the terms of the Siku Quanshu transcription SikuBERT was trained on, which its repository
does not state.

**float16 storage (`LZH_FP16`, default `all`; `off` rebuilds float32).** The student's `tok2vec/model` goes 62.25 → 34.21 MB (every tensor but the mix logits and gamma is float16; compute stays float32); `tok2vec_tag` (the old hash CNN, 6.0 MB) is a plain thinc model and stays float32, so a "both" build would save at most ~3 MB more and was not made. Only `tok2vec/model` and RECORD differ from the float32 wheel. Through the installed wheel (clean venv, no torch, run from outside the repo; 457 test docs) every headline is unchanged: raw LAS 74.24 / 74.24, UAS 78.58 / 78.57, SENTS_F 53.76 / 53.72; gold-token LAS 75.43 / 75.43, UAS, UPOS, XPOS, both leak slices and all four MISC F scores identical. Token-level disagreement against float32: raw 3 heads, 5 labels, 0 tags, 0 POS, 1 sentence start of 34,309 tokens (4 of 457 docs); gold tokens 7 heads, 10 labels, 0 tags, 0 POS, 1 sentence start of 34,233 (5 docs). Memory and speed (3 alternating runs each, warm cache, Chinese training running alongside, so read the ranges): RSS after load 312 → 232 MB, peak over the test set 485 → 397–401 MB, **peak on one 12,790-character call 928–978 → 869–937 MB** (activations, not weights, dominate it, so fp16 does not bring this under 512 MB), single-sentence p50 6.3–6.7 → 6.2–6.4 ms, cold load 0.11 s both. The loader refuses an unknown dtype, a listed tensor that is absent, and a tensor whose stored dtype contradicts the declaration (tried by hand on this model).

**int8 word embeddings (`LZH_INT8_WORD`, default `row`; `off` keeps them float16, `52` = six scales per row).** The 29 791 × 312 word matrix is 17.7 MB of the student's 26.8 and the biggest single piece of the wheel; it is now int8 with a float16 scale per row (`quantize_rows` in `sud_tinybert_infer.py`, recorded as `storage.int8` in the sealed meta), dequantised for the gathered rows only. `tok2vec/model` 34.21 → 24.97 MB, wheel 55.9 → **46.0 MB**. Quantisation error before building: relative error per row mean 1.8 %, worst 3.6 % (the `[unused…]` placeholders), no outlier rows among real characters. Through the INSTALLED wheel (clean venv, no torch, run from `/tmp`, 457 test docs) against the float16 build: raw LAS 74.24 → 74.25, gold-token 75.43 → 75.41, UAS 78.57 → 78.60 / 79.82 → 79.81, sentence F 53.72 → 53.84, UPOS/XPOS identical (88.64 / 92.71), leaked / unseen-sentence slice LAS 74.11 / 73.24 → 74.11 / 73.20, and the 193 tokens holding a character the training treebank never showed score identically (LAS 61.66, UPOS 55.96). **It is not bit-for-bit, though:** 139 heads and 110 labels of 34 309 raw tokens differ from float16 (78 of 457 documents), against 3 heads for float16 vs float32 — a net-zero shuffle, not a free lunch. Six scales per row (`LZH_INT8_WORD=52`) halves that (73 heads, 57 labels, 43 documents; LAS 74.25 / 75.45) for a wheel 1.9 MB larger (47.8 MB); it was built and measured, not shipped. Resources, three alternating runs each: RSS after load 232 → 206 MB, peak over the test set 398–401 → 357–362 MB, one 12 790-character call 937–940 → 919–924 MB (activations dominate it), single sentence p50 6.9–8.2 → 7.0–8.4 ms (noise; the Chinese run was training alongside), cold load 0.10 s either way. The loader refuses an unknown storage dtype or int8 field, an absent or unlisted scale, a `word` array whose dtype contradicts the declaration, a scale of the wrong shape, a group that does not divide the width, and `word` declared both float16 and int8 (all tried by hand). The shared `sud_tinybert_infer.py` is unchanged on float32 and float16 files: the old and new modules give bit-identical hidden states on the sealed en 0.3.1 (float32), ko 0.3.1 (float16) and lzh float16 encoders. All figures single seed.

Build: `bash scripts/package_sud.sh lzh` (defaults now name `training_lzh_siku_final_h256_s0/model-best` and version 0.3.6;
`LZH_SIKU=0 VERSION=0.3.5` rebuilds the previous generation). The script prints `v0.3.6` as the upload tag; no such
release exists, so the tag is the user's call.

### 2026-10-29 — `en_gum` 0.3.1 and `ko` 0.3.1 (parser hidden layer 256; ko gains a frozen encoder) — UPLOADED 2026-10-29 (`en-ko-v0.3.1`)

Both are **single-seed** (seed 0) and both widen the parser's hidden layer from 128 to 256, so the gain is encoder
**and** width together (the 128-wide baselines were not re-run at 256). Version bumps, not clobbers; 0.3.0 of each stays
live on the `v0.3.0` tag until the user uploads by hand (`gh release view v0.3.0 --json assets` to check). The closing line
`package_sud.sh` prints names a `v0.3.1` tag; no such release exists, so the target tag is the user's call.

**en_gum 0.3.1.** Same frozen TinyBERT-4L-312D, mix and hash-embed CNN; `parser` retrained with `hidden_width = 256`
(`training_en_gum_tinybert_hash_frozen_mix_h256_s0`). Chain: `ln -s training_en_gum_tinybert_hash_frozen_mix_h256_s0
training_en_gum_tinybert_h256; CORPUS_TAG=vnrulings6 bash scripts/build_en_gum_chain.sh tinybert_h256` (~50 min), then
`bash scripts/package_sud.sh en_gum` (its default now names `training_en_gum_sud_xw_tinybert_h256` and version 0.3.1;
`EN_GUM_BASE=training_en_gum_sud_xw_tinybert` rebuilds 0.3.0). Wheel `en_sud_ewt_gum-0.3.1` **80.9 MB** (0.3.0: 76.3).
Versus the downloaded 0.3.0 file by file: `config.cfg`, `meta.json`, `README.md`, `tok2vec/model`, `parser/model`,
`sud_subject/model`, `sud_shared/model` differ; `tagger`, `morphologizer`, `lemmatizer`, vocab strings identical.
The BERT weights are TinyBERT's, unchanged; `tok2vec/model` differs because the learned layer mix and gamma were retrained with the new parser.

| | 0.3.0 | 0.3.1 |
|---|---|---|
| LAS raw / UAS raw | 83.28 / 86.93 | **83.66 / 87.35** |
| LAS gp / UAS gp | 84.98 / 88.66 | **85.65 / 89.29** |
| sentence F raw / gp | 79.10 / 89.26 | 78.62 / 90.06 |
| TAG / POS / lemma raw | 94.45 / 94.57 / 95.50 | identical |

Raw LAS +0.38 is about two standard deviations of the old recipe's seed spread (sd ≈ 0.1–0.2); it is **not** separable
from the width change. Parity, measured: installed wheel (clean venv, no torch, run from outside the repo) against the
torch pipeline on 150 test documents, 19 401 tokens: 0 differences in head, deprel, tag, POS, morph, lemma, sentence start.
`check_tinybert_equiv.py` (302 test + 10 stress documents): max |torch − numpy| 7.7e-6, 47 682 tokens, 0 differing.
Peak RSS 427 MB over 150 documents (0.3.0: 331 MB over a different, shorter run: not matched). **MISC layer re-measured**
(`eval_misc_en_gum.py --rules`, 0.3.0 base → this base): Subject trained 78.13 → 78.85 (rule 64.21); Shared trained 63.06 → 64.58
(rule 54.96); Reported rule 66.67 → 64.79 on n = 42 (trained 36.56); Idiom 80.38 → 80.00, InIdiom 79.82 → 79.48. No ship
decision reverses. Files: `metrics/en_gum/metrics_en_gum_031_{gp,raw}.json`.

**ko 0.3.1.** Adds a **frozen `lassl/bert-ko-small`** (12L, 256-d, cased 51 200-piece WordPiece, **Apache-2.0** on the model card
and in the LASSL repo's `LICENSE`; its card lists Wikipedia and National Institute of Korean Language "Modu" corpora as
pre-training data, whose own terms were not checked) with a learned mix of 13 hidden states, beside the analyser-channel
hash CNN (listener 352), parser hidden 256. Arm: `training_ko_analyser_bert_h256_s0` (single-sentence recipe), stacked by
the senter chain: `AN=anbert bash scripts/build_ko_release.sh altstack` then `senter` (prefix `anbert` so the `config_ko_an_*`
records of the 0.3.0 generation are untouched), then `bash scripts/package_sud.sh ko` (default now
`training_ko_anbert_senter/model-best`, seals the encoder, version 0.3.1). `sud_tinybert_infer.py` now reads casing and
accent-stripping from the sealed meta (uncased en is the default; ko is cased, no NFD of Hangul), `seal_tinybert_tok2vec.py`
takes layers, width, vocab and source from the arm, and `make_xpos_config.py` reads the listener width of a TinyBERT-style
encoder from the source tagger (it returned 0, and the graft died on `(1067,352) -> (1067,32)`).

| test, whole treebank | 0.3.0 | 0.3.1 |
|---|---|---|
| LAS / UAS gold-preproc | 74.55 / 80.10 | **77.79 / 82.87** |
| LAS / UAS raw | 73.16 / n.r. | **75.09 / 80.57** |
| sentence F gp / raw | 97.74 / n.r. | 97.74 / 93.30 |
| TAG gp | 88.91 | 89.04 |

(n.r.: not re-read from the 0.3.0 file.)

**Storage: the shipped build keeps the encoder in float16** (2026-10-29; the float32 build is kept in `build_sud/ko_float32/`,
wheel sha256 `f7975334…d1a16`). `seal_tinybert_tok2vec.py --fp16 all` (`KO_FP16=all` in `package_sud.sh`, the default; `off` gives the
float32 build, `word` only the embedding matrix) stores every encoder tensor but the mix logits and gamma as float16; the forward pass
is float32 and each tensor is upcast per use, so only float16 copies stay resident. The choice is a recorded property of the artefact:
the sealed meta carries `storage = {dtype: float16, keys: [...]}` and `sud_tinybert_infer.py` REFUSES an unknown dtype, a listed key that
is absent, or an array whose dtype contradicts the declaration (all four cases tried by hand, each refused). On a float32 file the new
module is bit-identical to the old one, so the en_gum wheel is unaffected. No longer exact: max |torch − numpy| on probe documents
6.5e-3 (float32: 1e-4), so the figure that decides it is the installed wheel on the whole test set, clean venv, python-mecab-ko only, no
torch, `scripts/` off the path:

| installed wheel, whole test set | float32 | float16 (shipped) |
|---|---|---|
| gold-preproc UAS / LAS / POS / TAG / sent F | 82.87 / 77.79 / 83.25 / 89.04 / 97.74 | identical, 0 of 11 677 tokens differ |
| raw UAS / LAS / POS / TAG / sent F | 80.57 / 75.09 / 83.05 / 88.53 / 93.30 | 80.54 / 75.06 / 83.05 / 88.53 / 93.30 |
| raw tokens that differ | — | **3 of 11 672** (head and label, one document) |
| wheel / `tok2vec/model` | **108.6 MB** / 100.4 MB | **66.2 MB** / 54.9 MB |
| RSS after load | 408–436 MB | **306–308 MB** |
| peak RSS, 99 test docs + one 9 368-char call (3 runs) | 485–686 MB | **427–469 MB** |
| peak RSS, single-sentence run | 462–470 MB | **334 MB** |
| import spacy / `load()` (warm file cache) | 1.4–2.2 s / 0.5–0.8 s | 1.1–1.3 s / 0.46–0.49 s |
| single sentence p50 / p95 | 20–24 ms / 48–91 ms | 24 ms / 33–37 ms |

float16 costs 0.03 raw LAS (inside the 0.1 bar; 3 tokens) and nothing under gold tokens. Intermediate builds: embedding matrix only
(`word`) was 0 tokens different, 84.2 MB, peak 509–567 MB; every tensor float16 but upcast once at load was 66.2 MB, peak 479–538 MB.
Peak RSS is noisy (the float32 build alone spanned 485–686 MB across identical runs), so read the ranges, not the ends. About 100 MB of the
peak is NOT the encoder: python-mecab-ko memory-maps its 112 MB dictionary (`sys.dic` 80.6 MB, `matrix.bin` 20.6 MB, `model.bin` 10.6 MB)
and the pages it touches count towards RSS (they are file-backed and reclaimable). All three float16 runs peaked below 512 MB, so it
fits a 512 MB function on this measurement, with little headroom. Not measured: a truly cold file cache, other platforms, a 5 000-token call.

Float32 build, for the record: parity: WordPiece port
against `BertTokenizerFast` on all 35 861 word types and 30 000 random strings (Hangul, jamo, accents, CJK): 0 mismatches;
`check_tinybert_equiv.py`: max |torch − numpy| 9.6e-5 (a chunked stress document), 15 956 tokens, 0 differing; installed wheel
(clean venv, python-mecab-ko only, no torch) against the training directory on the whole test set, 11 672 tokens: 0 differences.
`verify_ko_release.sh` passes with `ARM=… BASE=… MORPH_ARM=… LEMMA_ARM=…` named; its tok2vec check now compares a torch
encoder by tensor value (`cmp_torch_tok2vec.py`), because re-saving a torch pickle changes 12 container bytes with every tensor
equal. Files: `metrics/ko/metrics_ko_anbert_senter_{gp,raw}.json`.

### 2026-10-28 — `en_gum` 0.3.0 (TinyBERT-frozen base arm) — UPLOADED 2026-10-28 (hash re-verified on the downloaded asset)

A new architecture and new weights, so this takes a **version bump rather than a clobber** (the ja/ko/la/sa
convention above): the 0.2.0 asset stays on `v0.2.0` and is the rollback. Uploaded to the existing
[`v0.3.0`](https://github.com/skalyan91/sud-spacy-parsers/releases/tag/v0.3.0) release (new asset name, so no
`--clobber`); `pip install -U` cannot pull it either way, since wheels are installed from release URLs.

**What changed.** `tok2vec` is now a **frozen TinyBERT-4L-312D** (`huawei-noah/TinyBERT_General_4L_312D`, uncased)
with a learned softmax mix over all five hidden states and one learned scalar, first word-piece per word,
concatenated with the previous 96-wide hash-embed CNN (listener width 408). `parser` is retrained on it. Everything
else in the pipeline keeps its place: `[tokenizer, tok2vec, parser, morphologizer, lemmatizer, tagger, sud_subject,
sud_shared, sud_reported_rule, sud_idiom]`.

**No torch at inference.** The wheel's encoder is `sud.TinyBertPlusHashNumpy.v1` (`scripts/sud_tinybert_infer.py`):
a numpy forward pass of the 4 BERT layers and a pure-python WordPiece tokenizer. Weights, the 30 522-entry vocab,
the BERT hyper-parameters, the mix logits and gamma are **sealed in `tok2vec/model`** (63 MB); the config names no
path (standing hazard 4). The training module `sud_tinybert_embed.py` (torch) is untouched and is not in the wheel.
`scripts/seal_tinybert_tok2vec.py` converts a trained arm and refuses to write unless the twin matches torch.

**Equivalence, measured** (`scripts/check_tinybert_equiv.py`, torch arm against sealed arm, 302 test documents plus
ten stress documents: 900- and 2500-word documents that must chunk at 256 pieces, the empty document, whitespace-only
tokens, a literal `[SEP]`, CJK, accents, 255/256/257-token runs):
max |torch − numpy| on the tok2vec output **8.3e-6**; full-pipeline analysis (head, deprel, tag, POS, lemma, morph,
sentence start, `sud_misc`) identical on **47 682 / 47 682 tokens**. The WordPiece port was fuzzed against
`BertTokenizerFast` on all 29 419 word types in train+test plus 30 000 random Unicode strings: **0 mismatches**
(the fuzz found two places where the fast tokenizer differs from the textbook BERT rules: unassigned code points
are kept rather than dropped, and a literal `[SEP]` inside a word is id 102).

**What was rebuilt, and why** (`CORPUS_TAG=vnrulings6 bash scripts/build_en_gum_chain.sh tinybert`, ~47 min).
The morphologiser, lemmatiser and XPOS tagger each have their own encoder and train on gold, so they do not read the
base: re-trained, they come out **byte-identical** to the 0.2.0 asset (`cmp`), which is why tag, POS, morph and lemma
scores are *identical* to 0.2.0 (tag 94.45) — the base arm's own 94.74 tagger is not what ships (the conditioned
XPOS tagger replaces it, as before). What does read the base is `sud_subject`/`sud_shared` (they annotate from its
parse, standing hazard 5), so those were re-trained against it; `sud_reported`/`sud_idiom` are rules and were
re-measured. Wheel versus 0.2.0, file by file: `config.cfg`, `meta.json`, `README.md`, `tok2vec/model`,
`parser/model`, `sud_subject/model`, `sud_shared/model` differ; `tagger`, `morphologizer`, `lemmatizer`, tokenizer,
vocab are byte-identical; `NOTICE/` added.

**Full deployed pipeline, both wheels measured in clean venvs from `/tmp`** (0.2.0 downloaded from the release;
it reproduces `metrics_release_en_gum*.json` exactly). Test split of `corpus_en_gum_sud_vnrulings6` for
`--gold-preproc`, of `corpus_en_gum_vnrulings6` (udep-resolved) for raw:

| | 0.2.0 gp | 0.3.0 gp | 0.2.0 raw | 0.3.0 raw |
|---|---|---|---|---|
| LAS | 82.90 | **84.98** | 81.71 | **83.28** |
| UAS | 87.13 | 88.66 | 85.79 | 86.93 |
| sentence F | 90.87 | 89.26 | 76.47 | 79.10 |
| TAG / POS / lemma | 94.45 / 94.66 / 96.24 | identical | 94.45 / 94.57 / 95.50 | identical |
| `comp:obl` F / `mod` F | 70.7 / 76.6 | 74.0 / 78.5 | 71.1 / 76.5 | 74.4 / 77.6 |

The one cost is gold-preproc sentence F (−1.6); raw sentence F rises 2.6. Files: `metrics/en_gum/metrics_en_gum_{020dl,030}_{gp,raw}.json`.

**MISC layer re-measured** (`scripts/eval_misc_en_gum.py`, gold tokens, test; 0.2.0 base → 0.3.0 base). No ship
decision reverses. Subject (trained) F 78.43 → 78.13 (rule 63.71); Shared (trained) 61.12 → 63.06 (rule 53.75);
Reported (rule) 63.01 → 66.67 on n = 42 (trained 31.01); Idiom 80.19 → 80.38 and InIdiom 80.00 → 79.82 (rule).
The Subject and Idiom changes are inside noise; the Reported figure rests on 42 tokens.

**Serverless sizing** (clean venvs, NumpyOps, laptop under other load, so latency is a range): wheel 22.9 → **76.3 MB**;
site-packages 160 → **215 MB**; cold load 0.15–0.4 s for both; peak RSS 155 → **331 MB** (5 200-token document:
355 → 594 MB); p50 per single sentence 2.9–5.6 ms → 4.7–10 ms; batched gold-preproc throughput 12.1k → 4.2k words/s.
Fits a 512 MB function; the 63 MB tok2vec is float32 (fp16 would halve it; not done here, since it breaks the 1e-6 equivalence — ko 0.3.1 does it, with the cost measured on the installed wheel).

**Caveats, stated plainly.**
- **SINGLE SEED.** The TinyBERT arm is seed 0 only. The 0.2.0 recipe has three seeds (raw LAS 81.71 / 81.76 / 81.91,
  sd ≈ 0.1), so +1.6 LAS is about 15 of its standard deviations, but the TinyBERT arm's own seed spread is unmeasured.
  Sentence F has a seed sd of about 0.8, so the 2.6-point raw gain is only ~3 sd of the old arm and uncertain.
- The `sud_subject`/`sud_shared` retraining is also single-seed.
- `en_sud_ewt` (EWT only) is NOT updated; it stays on the hash-CNN base.
- **Licence.** The encoder and vocab are Apache-2.0 (`NOTICE/` in the model directory carries the licence text and
  notice; `meta.json` lists the source). The only licence statement found is the Apache-2.0 `LICENSE` in the
  upstream TinyBERT project directory; the Hugging Face model card carries no licence field. The vocabulary is BERT-base-uncased's.

**Commands run** (all from the repo root, `.venv/bin/python`): `ln -s training_en_gum_tinybert_hash_frozen_mix_s0 training_en_gum_tinybert`;
`CORPUS_TAG=vnrulings6 bash scripts/build_en_gum_chain.sh tinybert` (train morph, lemma, xpos, sud_xpos, xposwarm, then
`graft_pipe.py`/`graft_xpos_tagger.py`: parse unchanged 8585/8585, donor tags reproduced 8585/8585);
`bash scripts/package_sud.sh en_gum` (seals, adds the Reported rule and Idiom, packages as 0.3.0);
`.venv/bin/python scripts/check_tinybert_equiv.py training_en_gum_sud_xw_tinybert build_sud/work_en_gum.seal corpus_en_gum_sud_tinybert/test.spacy`;
`scripts/eval_misc_en_gum.py <arm> --rules` for both arms; and in clean venvs, from `/tmp`,
`python -I -m spacy evaluate en_sud_ewt_gum <test.spacy> [--gold-preproc] --output ...` for both wheels.

### 2026-10-26, 08:40 UTC — `en_gum` re-clobbered at 0.2.0 (extended `comp:obl`/`mod` rulings)

Trained on the corpus relabelled by the extended VerbNet-class rulings (`docs/udep-relabel.md`,
"Extensions to the 2026-10-26 rulings"). Rebuilt with `scripts/build_en_gum_chain.sh vnrulings6`.
Only `tok2vec`, `parser`, `sud_shared` and `sud_subject` (plus config, metadata and strings) differ
from the previous asset; morphologiser, lemmatiser, tagger, tokeniser and vocab weights are
byte-identical, and tag, POS and lemma scores are identical. Verified on the DOWNLOADED wheel
(sha256 `e3a104fb…1ed6`, 22 945 697 bytes), loaded in a clean venv from a directory unrelated to the repo.

Base arm, three seeds per corpus (`scripts/seed_check_en_gum.sh`; the test gold differs between the
two corpora, so these are trends): LAS 81.11 → **81.79** (higher on every seed), UAS 85.92 → 85.79,
sentence F 77.79 → 76.98, `comp:obl` F 70.1 → 70.5, `mod` F 75.3 → 76.1. The sentence F and UAS
differences are inside the seed spread (sd about 0.8 and 0.3). A single-seed comparison had shown
−2.6 sentence F; the old corpus's seed 0 was a lucky draw.

Known leaks left in the labels: selected PPs kept as `mod` (`rely on`), locative adjuncts promoted
by G2/Wiktionary, and `from` on extent verbs. `metrics/release/metrics_release_en_gum.json` is now the `--gold-preproc` scoring, like every other
language's release file, measured on the DOWNLOADED wheel (test split of `corpus_en_gum_sud_vnrulings6`,
the corpus its own config names): LAS 82.90, UAS 87.13, tag 94.45, sentence F 90.87. The RAW scoring is
`metrics_release_en_gum_raw.json` (LAS 81.71, UAS 85.79, POS 94.57, lemma 95.50, sentence F 76.47,
`comp:obl` F 71.1, `mod` F 76.5) and is the figure for running text, since gold pre-segmentation hides
how well the parser starts sentences (standing hazard 11). The previous file (LAS 81.86, UAS 86.83,
sentence F 91.99) was most likely `--gold-preproc` too, though its setup was not recorded. Neither wheel's training config sets `gold_preproc = true`
(a reader option with no effect at inference). Rollback copy of the previous asset: `release_backup_en_gum_v0.2.0/`
(untracked).

### 2026-08-23 — `sa` re-clobbered at 0.3.0

The `Reported` rule, re-tuned against the base it actually ships on: test F 48.76 → **53.05** as the
wheel runs. A **code-only** change — all six weight files are byte-identical to the previous asset,
verified out of the downloaded wheel. See [`sud-misc-layer.md`](sud-misc-layer.md).

### 2026-08-22, 19:47 UTC — `zh`, `id`, `lzh` (0.2.0) and `ta` (0.1.0) re-clobbered

The `SEG_BATCH` memory cap in `char_seg_tokenizer.py` and `ta_tokenizer.py`. A **source-only**
change: every model byte is unchanged. Each wheel was rebuilt by unpacking the released asset,
editing the bundled file and repacking, so `RECORD` and those two files are the only entries that
differ, and all four reproduce their previous token stream and full-pipeline parse digest exactly.

The defect it fixes is worth reading even if you never hit it: a tokeniser that batched its whole
input into one `predict` call cost 10–14 kB per character of the calling string. Every metric in this
repo is computed sentence by sentence, so it looked healthy for four languages and was invisible
until someone handed it a book. `te` was not touched — its lookup splitter runs no segmenter.

### 2026-08-22, earlier — `zh` re-clobbered at 0.2.0

The traditional jieba dictionary replaced the `t2s`-the-text channel. **Only the tokeniser changed**
— every model weight is byte-identical to the previous asset, verified by hashing them out of the
downloaded wheel — so the gold-preproc results are untouched and only the raw figures moved. See
[`results-notes.md`](results-notes.md).

### 2026-08-19 — `lzh` and `yue` re-clobbered; `ta` and `te` first released

`ta_sud_ttb_mwtt` and `te_sud_mtg` released at 0.1.0, both CC BY-NC-SA 3.0. Verified after upload by
hashing `parser/model` and `tok2vec/model` out of the *downloaded* assets, then installing from the
public release URL into a clean target with `scripts/` off `sys.path`. See
[`dravidian.md`](dravidian.md).

### 2026-08-08 — ⚠ `zh` shipped unable to segment

The wheel published on 2026-08-08 **could not segment at all**: it shipped with no
`tokenizer/segmenter/` directory and returned each input string as a single token. It has been
rebuilt and re-uploaded at the same version.

**If you installed `zh_sud_gsd` before 2026-08-09, reinstall with `--force-reinstall`** — `pip
install -U` will not replace it, since the version is unchanged. Every model weight is byte-identical
between the two builds, so no score moved: the gold-preproc figures never ran the tokeniser and were
correct throughout.

The lesson is in [`packaging-and-release.md`](packaging-and-release.md): a component that silently
loses an input must refuse to load, and the model to verify is the **reloaded** one, never the
in-memory one.

## Which release figures were stale, and on what

`metrics/release/*.json` is measured on the arm each wheel ships, identified by hashing
`parser/model` out of the **downloaded** wheel. A training directory of the right name is not
evidence. Re-measured 2026-08-23 against the downloaded assets. **Ten of the fourteen wheels were
quoting a figure from an arm they no longer ship.**

| file | was | is | why |
|---|---|---|---|
| `metrics_release_la.json` | LAS 71.72 | **73.23** | described the pre-lemma-vector arm; the 0.3.0 wheel is `training_la_lemvec_sud` |
| `metrics_release_la_ittbproiel.json` | LAS 75.90 | **77.67** | same |
| `metrics_release_la_perseus.json` | LAS 53.53 | **53.91** | same |
| `metrics_release_sa.json` | LAS 37.35 | **48.54** | described the 0.1.0 wheel; two generations of retraining have landed since |
| `metrics_release_ta.json` | *(absent)* | LAS 59.73 | ta was released without one |
| `metrics_release_te.json` | *(absent)* | LAS 69.06 | te was released without one |

`en`, `en_gum`, `id`, `zh`, `ja` and `ko` were re-verified and reproduce their files **exactly**,
which is what validates the method for the six re-measured above.

**`ar`, `fa`, `lzh` and `yue` were stale for the same reason, and it is the one this repo keeps
paying for: the arm was re-released and the metric was not re-measured.** Every one of the four
release files was written by `7191f11` on 2026-08-12, and every one of the four wheels was rebuilt
after that date on a *different arm*:

| | published (08-12) | the arm actually shipping | re-measured |
|---|---|---|---|
| `ar` | 83.67 / 77.34 / 62.90 | `training_ar_vocal_sud_idiom` — the vocalisation-augmented arm adopted by `ea1886f` (08-14) | **83.05 / 76.76 / 62.78** |
| `fa` | 90.61 / 87.18 / 79.20 | `training_fa_vocal_sud_xpos` — same commit | **90.98 / 86.29 / 79.81** |
| `lzh` | 82.92 / 77.20 / 66.47 | `training_lzh_seg_sud_xw` — the sentence-segmenting arm, after `0d49e18` (08-19) restored the annotators' `@tmod`/`@lmod` | **81.98 / 76.46 / 67.11** |
| `yue` | 72.37 / 64.51 / 46.15 | `training_yue_sud_xpos` — after `05539b9` (08-19) kept yue's subtypes and fixed three packaging defaults that named the wrong arm | **75.22 / 67.29 / 52.17** |

Each wheel's `parser/model` was hashed out of the downloaded asset and found **byte-identical to the
arm `package_sud.sh` names**, so no model is stale and nothing needed retraining — only the numbers
were wrong. Each was then re-evaluated on the test split of the corpus its own `config.cfg` names
for train and dev, which is what the earlier attempt got wrong: `fa` on `corpus_fa_ext` rather than
`corpus_fa_sud` reads LAS 87.28 instead of 86.29, and picking the corpus by name rather than by
asking the arm is how a one-point error gets into a table.

The two subtype restorations move `comp:obl` F most (`yue` +6.0, `lzh` +0.6), which is expected:
they change the label inventory the metric is computed over. **Rare labels pay first, and they are
also the first to move when the gold moves.**

⚠ **`ja` must be scored through `scripts/eval_ja_infl.py --reader infltag`.** It reads a tokeniser-supplied input channel that
`spacy evaluate --gold-preproc` does not build, and scoring it with the stock reader reports LAS
72.06 instead of 90.04 — a measurement of the model with one of its inputs deleted.
