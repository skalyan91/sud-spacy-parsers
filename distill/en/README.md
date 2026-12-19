# en teacher-to-student distillation (prepared 2026-10-31, NOT RUN)

Protocol of the lzh run (`scripts/run_lzh_distill.sh`), as already adapted for ko and la: a fine-tuned larger-encoder teacher must beat
the student by >= 3 dev LAS; it labels clean silver text; six students (gold-only `base` vs gold+silver `dist`, seeds 0-2); real gain =
mean test LAS +1.0 with every dist seed above every base seed. Nothing here was trained, uploaded or committed; no GPU, pod, LLM or model
download was used (the teacher encoder `bert-base-uncased` and the silver shard were already in the local Hugging Face cache). Every
number marked "measured" was measured on the Mac, CPU only. Run from the repo root with `.venv/bin/python` (3.12).

## 1. Corpus, student, scoring convention

Gold: **`corpus_en_gum_vnrulings7/en_ewtgum-sud-{train,dev,test}.relabeled_ext.udep_resolved.agreefix.spacy`** (CoNLL-U in `assets_en_vnrulings7/`).
10-sentence docs: train 2 028 docs / 20 273 sentences / 340 324 tokens; dev 303 / 3 023 / 43 580; test 302 / 3 014 / 43 403; 49 XPOS values.
**Do not compare with 83.66 / 85.65**: those are the 0.3.1 wheel on the vnrulings6 test set (and a different pipeline). Baselines are retrained here.

Student: `distill/en/config_en_student.cfg` = `configs/config_en_gum_tinybert_hash_frozen_mix_h256.cfg` (frozen TinyBERT-4L-312D with learned
layer mix + hash CNN width 96, tagger, `TransitionBasedParser.v2` hidden 256, listener width 408) with exactly four changes (diff it):
paths -> vnrulings7; `max_steps` 40000, `patience` 8000; `learn_rate.total_steps` 40000 (**the schedule reaches exactly 0 at total_steps**; the
shipped 20 000 would train nothing after step 20 000, the lzh/ko lesson); `score_weights` tag 0 / UAS 0 / LAS 1 so `model-best` is chosen on dev
LAS alone (the shipped selector is tag 0.5, and silver TAG is teacher-made). Both arms get the same budget. The shipped arm used 20 000 steps,
so the retrained base is a 40 000-step arm, not a reproduction of 0.3.1.

**Scoring convention** (`score_en.py`, whole 10-sentence docs, bare `[tok2vec, tagger, parser]`, punctuation excluded by spaCy's scorer):
- `gold` = predicted doc built from the gold words and spaces, no forced sentence breaks. **This is the decision metric**: it isolates the parser,
  and is the lzh convention (`score_bare_lzh.py`). It differs from `--gold-preproc` only in not splitting docs into sentences.
- `raw` = `nlp.make_doc(gold text)` with the rule tokeniser, spaCy aligns. Reported beside it; the regime users meet. English needs no
  gold_preproc (spacing matches), and the two agree closely (below), so a gain that appeared only on `gold` would be suspect.

**Measured: the shipped 0.3.1 parser arm (`training_en_gum_tinybert_hash_frozen_mix_h256_s0`, trained on vnrulings6) scored on vnrulings7**:

| | dev UAS / LAS | test UAS / LAS | SENTS_F | TAG |
|---|---|---|---|---|
| gold tokens | 88.36 / **84.61** | 87.67 / **83.81** | 82.1 / 78.4 | 94.9 |
| raw (rule tokeniser) | 87.89 / 84.23 | 87.35 / 83.58 | 82.3 / 78.6 | 94.8 |

This is a stale-corpus model on the new gold, so it is a floor for the retrained base, not its value. **Headroom gate: teacher dev gold-token LAS
>= base dev LAS + 3.0**, using the retrained base (`BASE_ONLY=1`, below, three seeds); expect about 84.6 + 3 = **87.6** if the base moves little.
Caution: the bare parser leaves spaCy's placeholder label `dep` on ~0.1 % of tokens (16 tokens in the first 60 dev docs). It is a
scoring penalty for every arm alike, and a labelling hazard (section 5).

## 2. Teacher

| encoder | HF id | licence | architecture | note |
|---|---|---|---|---|
| **bert-base-uncased (first choice)** | `google-bert/bert-base-uncased` | **Apache-2.0** (model card fetched 2026-10-31) | BertModel 12L-768D, 110 M, 30 522 pieces (config.json read from the local cache) | already in the HF cache on this Mac (421 MB, not re-downloaded); identical vocabulary to the student's TinyBERT; no code change |
| bert-large-uncased (fallback if base fails the gate) | `google-bert/bert-large-uncased` | **Apache-2.0** (card fetched) | 24L-1024D, 336 M, uncased; the card says "30,000" pieces, the true vocabulary is 30 522 (known from the BERT release, **not read from its config.json here**: check after download) | `--hidden 1024` is built into `config_en_teacher_large_ft.cfg`; ~3x the time |
| roberta-large, deberta-v3-large | `FacebookAI/roberta-large` (MIT), `microsoft/deberta-v3-large` (MIT) | not verified here | need a NEW encoder class | `BertModel.from_pretrained` on a RoBERTa checkpoint loads silently and is wrong (position-id offset, byte-level BPE needing `add_prefix_space=True` with `is_split_into_words`). `distill/la/la_teacher_code.py` already registers `sud.AutoTransformerPlusHash.v1` (AutoModel); a copy with `add_prefix_space=True` and a RoBERTa-aware first-piece gather would do. DeBERTa-v3 needs a SentencePiece word-id mapping and fp32 relative attention. Try only if bert-large fails the gate |

`make_en_teacher_config.py` writes `config_en_teacher_ft.cfg` (fine-tuned, `freeze = false`, warmup_linear 1000 / 20 000, peak 1e-4, eval every 500,
patience 5 000: the lzh `ft` recipe), `config_en_teacher_frozen.cfg` (same encoder frozen, layer mix only), `config_en_teacher_large_ft.cfg` and the
student config. Identical to the student except encoder, listener width (hidden + 96 = 864 / 1120) and optimiser, so a gap is the encoder's.
**Case**: both encoders are uncased (the HF fast tokenizer lower-cases itself) and both keep the hash CNN over NORM/PREFIX/SUFFIX/SHAPE, which
sees capitalisation; teacher and student therefore read the same input. Validated (measured): all four configs parse with thinc
`Config(interpolate=False)`; a 3-step CPU `spacy train` of `config_en_teacher_ft.cfg` with the real cached bert-base-uncased weights initialised,
trained and evaluated end to end (7.5 min under a load of 25; output written to the session scratchpad, not the repo). Only quality is untested.

## 3. Silver text

**Local, no download**: `allenai/c4` `en/c4-train.00000-of-01024.json.gz` in `~/.cache/huggingface/hub` (305 MB, **356 317 documents**, 0.1 % of C4,
mostly forums, blogs, shops, reviews, news, how-to: the web registers EWT and GUM's reddit/vlog/how-to/travel/interview genres sample). Also local:
`wikimedia/wikipedia` 20231101 for **ko and te only** (no English); `corpus_en_tokens.txt` (1 MB, **is the EWT text itself**, unusable);
`assets_provo` (eye-tracking CSV, 55 short passages, unusable). From the 3 000 documents measured, the shard yields ~21 sentences per
document, so 60 000 documents -> ~1.2 M candidate sentences, far more than the 150 k wanted. **The default needs nothing downloaded.**

| source | licence | fit | notes |
|---|---|---|---|
| C4 en (local shard; more shards `c4-train.0000N-of-01024` ~300 MB each) | **ODC-BY 1.0** plus Common Crawl terms of use (dataset card fetched 2026-10-31); underlying page copyright is NOT licensed | web text: closest to EWT/GUM; already line-filtered (terminal punctuation, >= 3 words, no boilerplate) | attribution owed: cite C4 (Raffel et al. 2020) and Common Crawl in `NOTICE/` |
| English Wikipedia | CC BY-SA 4.0 + GFDL | encyclopaedic; GUM has a wiki-like academic/news slice only | attribution + ShareAlike; compatible with the wheel's CC BY-SA 4.0; ~30 min download per dump shard (not done) |
| StackExchange dump | CC BY-SA (2.5/3.0/4.0 by post date; per-post attribution) | Q&A (EWT has Yahoo answers) | mixed licence versions: legal review before use |
| Project Gutenberg | public domain in the US (header/footer and trademark terms to strip) | fiction (GUM fiction) but archaic | out-of-register for EWT |
| OpenWebText, Reddit dumps (Pushshift), CC-News | no clear licence / user content under platform ToS / publisher copyright | register match for reddit/news | **not recommended**; not verified |

The wheel ships weights, not text; the silver is training data whose labels come from a teacher, the same position as the treebanks.
ShareAlike sources are therefore compatible with a CC BY-SA 4.0 wheel in practice; C4's ODC-BY needs only attribution. This is not legal advice and I did not verify any term beyond the cards named.

### `build_en_silver.py`

Adapted from `scripts/build_lzh_silver.py`. Sentences: `en_common.split_sentences`, a **rule splitter, not the parser** (boundary at `. ! ?` + closers
before an upper-case letter/digit/opener, abbreviation and initial exceptions, line breaks always split), so silver windows do not inherit the
teacher's segmentation. Measured on gold dev+test docs (`--measure-splitter`): **P 98.6, R 72.8**; the misses are gold sentences with no final
mark or a lower-case start (headings, fragments), which the filters drop anyway. The saved words-only docs carry the rule starts in `SENT_START`;
`teacher_label_en.py` strips them before parsing and reports agreement. Tokenised sentence by sentence with `spacy.blank("en").tokenizer`
(the released tokeniser is `spacy.Tokenizer.v1` with the stock English rules: `build_sud/work_en_gum/config.cfg`, no custom code), joined
with one space between sentences, then re-checked for gold overlap on the final tokens.

**Shingle = 8 words** (lower-cased alphanumeric tokens). Measured hit rate of 61 902 C4 candidate sentences (3 000 documents) against all gold
train+dev+test (`--measure-leak`):

| n words | 4 | 5 | 6 | **8** | 10 | 12 | 15 |
|---|---|---|---|---|---|---|---|
| any gold | 24.57 % | 4.56 | 0.63 | **0.015** | 0.005 | 0.003 | 0.002 |
| test only | 7.36 | 0.87 | 0.06 | 0.000 | 0.000 | 0.000 | 0.000 |

8 is the shortest length on the plateau (n <= 6 is catching collocations, n >= 8 only copies). C4 and EWT/GUM barely overlap
(9 of 61 902 sentences at n = 8): that web text is *not* mostly in this shard; a full C4 or CC-News would contain more of the same pages,
so the measurement is per sentence and should be repeated on any new source (`--measure-leak --c4 FILE`). **Gold's own leak**: dev/test
sentences sharing an 8-word shingle with TRAIN: dev 0.33 %, test 0.30 % (5-word: 4.8 / 5.7 %; 12-word: 0.00 / 0.03 %), so English test
is clean of near-duplication, unlike ko's ~6 %.

**Gold profile** (train, measured, `gold_profile.json`; thresholds are derived from it, never hard-coded): tokens/sentence mean 16.8, p1 = 1,
p99 = 60 (the filter floors the minimum at 4 tokens); sentence-final mark **83.96 %** (below the 0.9 cut, so the final-mark filter is OFF and
the window-level one acts instead: windows must have a final-mark share >= the gold window p5 = 0.4); starts upper-case 91.1 % (filter on:
below 0.8 rule rarely); URLs/e-mails **1.31 %** (< 5 %: sentences containing them are rejected); markup 0.25 % (rejected); unbalanced
quotes/brackets 1.68 % (rejected); all-caps 0.85 % (rejected); digit share 1.05 %; character inventory 152 characters seen >= 2 times
(anything else is rejected: emoji, symbols); window mean tokens/sentence p1-p99 = 4.30-37.4. Rejection by `--rare 0.05`: a property
rare in gold becomes a filter; a common one does not. Also: exact duplicates, a cap of 3 windows per source document and 60 per domain.
**Proven firing** (`--selftest`, real gold sentences re-used as an edition would, all PASS): gold-overlap, no-final (forced on), URL/e-mail, markup,
unbalanced, all-caps, length, odd character, lower-case start, duplicate, three window-level cases, and the splitter's abbreviation handling.
A smoke run on 1 500 C4 documents kept 28 060 of 31 291 sentences (length 1 070, unbalanced 694, lower start 642, odd char 249, URL 204,
duplicate 233, all-caps 79, markup 57, gold overlap 3) and wrote 40 windows (400 sentences).

Known distribution shift (section 7): C4 sentences are 100 % punctuated, GUM/EWT 84 %; no headings, chat fragments or emoticons.

## 4. Commands, in order

```bash
PY=.venv/bin/python
# Mac, CPU, nothing downloaded (all done once; configs/profile are already written)
$PY distill/en/make_en_teacher_config.py
$PY distill/en/build_en_silver.py --selftest
$PY distill/en/build_en_silver.py --measure-splitter
$PY distill/en/build_en_silver.py --measure-leak --max-docs 3000
$PY distill/en/build_en_silver.py --out distill/en/silver/silver_words.spacy --max-docs 60000 --sentences 150000 --audit 5   # CPU, est. 1-2 h; then READ the audit windows
# Pod (A40, repo at /workspace/sud with corpus_en_gum_vnrulings7/, models/tinybert_general_4l_312d/, scripts/, distill/en/, silver/silver_words.spacy)
huggingface-cli download google-bert/bert-base-uncased --local-dir models/bert_base_uncased --include "*.json" "*.txt" "model.safetensors"
BASE_ONLY=1 PAR=3 bash distill/en/run_en_distill.sh     # baseline first: three seeds, gives the real dev LAS for the gate
TEACHER=1 bash distill/en/run_en_distill.sh             # teacher + gate. STOP if teacher dev gold LAS < base dev mean + 3.0
bash distill/en/run_en_distill.sh                       # label silver, six students (PAR=6), score, decide.py
```
`run_en_distill.sh` is modelled on `scripts/run_lzh_distill.sh`: `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
six students concurrent on one A40, and `--training.optimizer.learn_rate.total_steps $STEPS` beside `--training.max_steps $STEPS`. `RUNS="base 2;dist 2" PAR=2`
starts a subset. The `BASE_ONLY` run reuses the same `out/base_s*` so the final run need not redo it (it re-trains; pass `RUNS="dist 0;dist 1;dist 2"` to skip them).

## 5. Labelling and TAG

`teacher_label_en.py`: words-only docs in, the pipeline run on docs rebuilt from words and spaces only (no preset boundaries), out: ORTH, SPACY,
HEAD, DEP, SENT_START (the **teacher's**) and TAG. TAG policy: la dropped TAG because its student's label file came from a different arm
(KeyError `CD`). Here the teacher and student train on the **same** gold, so the tag set is identical (49 values); the script asserts every
teacher TAG and DEP occurs in gold train, drops the TAG column with a warning otherwise, and `--no-tag` removes it. The parser arm's tagger is
discarded at packaging (the shipped XPOS tagger is the separate warm-started one, `docs/xpos.md`), so TAG only shapes the shared hash CNN.
**Unseen label `dep`** (measured with the stand-in student): spaCy's placeholder, ~9 tokens per 6 300, in 8 of 40 docs. The script drops such
docs, counts them, and aborts above `--max-bad-docs` 0.35. This biases silver towards easier docs; read the rate on the real teacher, and
consider the alternative of dropping only the offending sentence if it exceeds ~10 %.
**Segmentation agreement** (stand-in, 40 docs): teacher sentence starts vs rule splitter P 86.4 / R 98.8, 50 % of docs differ in sentence count (the
teacher splits more, e.g. at colons and fragments). The students train on the teacher's boundaries, as in lzh.
Smoke-tested (stand-in = the shipped student, since no teacher exists): 32 of 40 docs kept, 6 309 tokens.

## 6. Cost (A40 $0.59/h; estimates from the lzh figures, not measured for en)

| step | GPU time | cost |
|---|---|---|
| base x3 (BASE_ONLY, TinyBERT frozen, 40 k steps, 3 concurrent) | ~2-3 h | ~$1.5 |
| teacher bert-base-uncased, 20 k steps | ~1.5-2 h | ~$1-1.2 |
| (fallback) bert-large-uncased, 20 k steps | ~4-5 h | ~$2.5-3 |
| label 15 k docs (~2.5 M tokens) | ~0.2 h | ~$0.1 |
| six students, 40 k steps, six concurrent | ~4-6 h | ~$2.5-3.5 |
| **total** | | **~$5-7** (about $8-10 if bert-large is needed) |

## 7. Licences for `NOTICE/`, and risks

NOTICE (only if adopted): teacher `google-bert/bert-base-uncased`, Apache-2.0, (model never shipped, labels only); silver `allenai/c4` ODC-BY 1.0 +
Common Crawl ToU, Raffel et al. 2020; the existing TinyBERT Apache-2.0 notice and GUM CC BY attribution stay. Wheel remains CC BY-SA 4.0.
Pretraining text of bert-base-uncased (BooksCorpus + English Wikipedia) is not a licence issue for labels; not examined further.

1. **Headroom may be thinner than lzh's 5.3.** The student is 84.6 dev LAS with a frozen 4-layer encoder; a fine-tuned bert-base typically gains
   3-5 LAS over such a student on English dependency parsing, which straddles the +3 gate. Expect bert-large to be needed for a comfortable margin.
2. **Domain shift.** C4 is punctuated, cleaned web prose; GUM's academic, fiction, biographies, interviews and conversation, and EWT's emails, answers,
   weblogs, are only partly covered. Wikipedia would cover GUM's wiki-like genres. The window filter does not measure genre; `--audit` is the only check.
3. **Teacher quality caps the student on out-of-genre text**; the student can inherit the teacher's comp:obl/mod rulings noise (those are LLM- and rule-made).
4. **The `dep` placeholder and segmentation disagreement** (section 5) are not seen by any aggregate metric.
5. **Test comparability.** Compare only base and dist trained here (same corpus, steps, selector). Raw and gold-token LAS must agree in sign. English
   test has ~0.3 % shingle overlap with train, so no near-duplicate inflation.
6. **Single-sentence vs doc regime.** The en student trains and is scored on 10-sentence docs; silver docs match (10 contiguous sentences of one document,
   mean tokens/sentence checked against the gold window range).
7. Adopting a winner means rebuilding the 0.3.x chain (`build_en_gum_chain.sh`), re-measuring the MISC layer (hazard 5), and re-exporting the numpy
   forward pass (`seal_tinybert_tok2vec.py` is unchanged: the encoder stays TinyBERT; only `parser` weights and `tok2vec` mix/hash CNN would differ).
8. Seeds: 3 per arm; the lzh result needed every dist seed above every base seed.

## Files

`README.md`, `en_common.py` (splitter, shingles, predicates), `build_en_silver.py`, `make_en_teacher_config.py`, `config_en_student.cfg`,
`config_en_teacher_ft.cfg`, `config_en_teacher_frozen.cfg`, `config_en_teacher_large_ft.cfg`, `gold_profile.json`, `teacher_label_en.py`, `score_en.py`,
`decide.py`, `run_en_distill.sh`.
