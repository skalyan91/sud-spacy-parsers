# la teacher-to-student distillation (prepared 2026-10-31, NOT RUN)

Protocol of the lzh run (teacher over a fine-tuned larger encoder, clean silver text, teacher parses it, six students gold-only vs gold+silver,
decision rule fixed in advance), adapted to Latin. Nothing here was trained, uploaded or committed; no GPU, pod or LLM was used. Everything
runs from the repo root with `.venv/bin/python` (3.12).

## What is different from lzh

1. **No transformer student.** The shipped parser (`training_la_lemvec_sud/model-best`, `LA_BASE` default, LAS 71.72 -> 73.23) is a hash-embed CNN
   with a transition parser (hidden 128). Its embed `sud.LemmaVecFeatsEmbed.v1` reads **predicted** lemma vectors and twelve per-feature morphology
   tables: the frozen `morphologizer` + `lemmatizer` (sourced from `training_la_aug_lemma/model-best`) sit in FRONT of the parser and are listed in
   `annotating_components`, so the parser reads their predictions at train time too (not gold). **Decision: silver docs carry words and the
   teacher's HEAD/DEP/SENT_START (+LEMMA for the augmenter) only.** The student's frozen annotators re-predict lemma and morphology from the
   (augmented) surface form on every step, which is what the student sees at inference. Storing teacher MORPH would be wrong twice: it is never read,
   and an unset and an empty MORPH are different inputs (CLAUDE.md). TAG is not stored either (see "Smoke test").
2. **Teacher = the same stack with the encoder swapped in** (`sud.AutoTransformerPlusHash.v1`: transformer mix of all layers + the identical
   lemma-vector/morphology CNN branch, width 768+96). Same frozen annotators, augmenter, parser hidden width (128; `--hidden 256` is available),
   corpus. A teacher-minus-student gap is therefore the encoder.
3. **The gold is bimodal in punctuation** (measured on the plain train file): ITTB 22 775 sentences, 17.2 tok/sent, 0.071 commas/tok, every sentence
   ends in `. : ; ?`; Perseus 1 334 sentences, same style; **PROIEL 16 196 sentences (30 % of train tokens) has no punctuation at all**, one verse per
   sentence. The lzh lesson (match the gold punctuation profile) therefore needs two profiles; see `build_la_silver.py`.
4. **Non-projectivity.** 63 % of attachment errors sit in non-projective sentences and 37.4 % of test sentences carry a crossing arc. The
   transition parser is trained with the pseudo-projective scheme (`mod||subj` labels, lifted on output; I regenerated the label files and the
   `||` composite labels differ from the shipped ones), so teacher trees are **not** projective-only. `teacher_label_la.py` reports the crossing rate
   of the teacher's output; `score_bare_la.py` splits LAS by gold sentences with and without a crossing arc. A stand-in labeller (the shipped student)
   gives 23.3 % crossing-sentences on silver against 37.4 % in gold, i.e. under-production; check the real teacher's figure before training students.
5. **Students need no torch.** They can train on the CPU (the Mac mini of the `skmm` note, 12 cores, single-threaded BLAS, 3 concurrent) for free;
   `STUDENT_GPU=0` uses a pod. Only the teacher and the labelling need a GPU. Step time on CPU is **unmeasured** (the old baseline log hit its 20 000-step
   cap at epoch 28 and does not record time); time the first 500 steps before committing.

## Corpus (task 1)

Shipped parser arm (`scripts/train_la_lemvec.sh`, `scripts/package_sud.sh` `la)` default, `docs/latin.md`):

| role | path | tokens |
|---|---|---|
| train | `corpus_la_ext_macron/la_ittbproiel-sud-train.relabeled_ext.macron.spacy` (rendered per epoch by `sud.la_orth_variants.v1`) | 586 604 (40 305 sents) |
| dev | `corpus_la_ext_union/dev` (`plain.spacy` + `macron.spacy`) | 43 805 |
| test | `corpus_la_ext/la_ittbproiel-sud-test.relabeled_ext.spacy` (plain) | 54 897 |

All converted from `assets_la/la_ittbproiel-sud-{split}.relabeled_ext[.macron].conllu` (ITTB+PROIEL+Perseus, 10 Aug 2026). `corpus_la_sud` (5 Aug) is
the MISC-layer corpus, not the parser's. Verified: converting those CoNLL-U again reproduces the shipped `.spacy` tokens, sentences and heads exactly.

**What is newer and reproducible without an LLM:** `apply_udep_rules.py` (the derived-rule residue commits, `.udep_ruled`) was applied to fa, lzh, ja
and en but `udep_residue_audit.TREEBANKS` has no `la`, so la was never ruled, though 13 234 train tokens (2.26 %) are still `udep`. The English-only steps
(`relabel_vnrulings`, `fix_verb_agreement`, `resolve_udep`) do not apply to Latin. `build_la_corpus_latest.py` runs the same audit
(80 rules at >= 20 committed / >= 90 %, derived from the macron train file) and writes
**`distill/la/corpus_la_ruled_20261031/`** (CoNLL-U + `.spacy` + `dev/`), leaving `assets_la/` untouched. Token-level diff against the shipped arm's corpus
(DEPREL only; forms, heads, sentences identical): **train 429 tokens (0.073 %), dev 25, test 32**; largest changes `udep->comp:pred` 153,
`->cc` 97, `->mod` 97, `->comp:obj` 35, `->det` 30 in train. It is tiny (the repo skipped languages below ~0.1 %), so it is optional, but using it
costs nothing and is "the latest". **Do not compare students with the shipped 73.23**: the test gold changed by 32 tokens and the selector differs;
the matched `base` arm is the only baseline. For reference the shipped model scores LAS 72.33 / UAS 78.95 / SENTS_F 76.61 on the ruled test and 76.08
LAS on dev under `score_bare_la.py` (whole docs, gold tokens, which reads about 0.9 below the `--gold-preproc` figures).
If you would rather keep the exact shipped corpus, set `CORPUS` in `make_la_teacher_config.py` and the paths in `run_la_distill.sh`.
`labels_la_ruled/` was regenerated by `init_aug_labels.py` (parser labels differ from `labels_la_lemvec/`: `punct||udep` -> `conj:coord`,
`comp:obj||udep` -> `cc||comp:obj`; the tagger set is identical at 2 342).

## Teacher (task 2): `make_la_teacher_config.py`, `la_teacher_code.py`

| encoder | HF id | licence | architecture | note |
|---|---|---|---|---|
| **Latin BERT (recommended)** | `latincy/latin-bert` (HF port of Bamman & Burns 2020, v1.2.0) | MIT (model card; the original `dbamman/latin-bert` repo is MIT, weights licence not separately stated) | `BertModel`, 12L/768, 111 M, 32 900 subwords | loads in the existing `sud.TinyBertPlusHash.v1`. Uncased; the card does not say j/v are folded, so the config writes `latin_bert_char_map.json` (lower-case, strip macrons/breves, j->i, v->u, one-to-one so word/piece alignment is untouched). Pretraining text is "Latin texts" (per the paper: Perseus, Latin Library, Patrologia Latina and others, ~640 M tokens; not confirmed here) |
| XLM-R base / large | `FacebookAI/xlm-roberta-base` / `-large` | MIT (base confirmed on its card; large not checked) | RoBERTa; 278 M / 560 M | whether Latin is among its 100 CC-100 languages is **not confirmed** (card does not list them; I believe it is). Needs `AutoModel`: `BertModel.from_pretrained` on a RoBERTa checkpoint loads without error and is wrong (position-id offset, 1-row token types). The new `la_teacher_code.py` registers `sud.AutoTransformerPlusHash.v1` (identical to `TinyBertPlusHash.v1` but via `AutoModel`/`AutoConfig`, reusing the alignment code of `scripts/sud_tinybert_embed.py` unchanged) |
| mBERT | `google-bert/bert-base-multilingual-cased` | Apache-2.0 (not re-checked) | BERT | I do not believe Latin is among its 104 languages; not recommended |

Validated: `config_la_teacher_ft.cfg` (Latin BERT) and `config_la_teacher_xlmr_ft.cfg` load with thinc `Config(interpolate=False)`; with a tiny random
local BERT standing in for the weights (no downloads), `init_nlp` builds `[morphologizer, lemmatizer, tok2vec, tagger, parser]` and a forward pass
runs through transformer + lemma-vector CNN. Fine-tuning schedule as lzh `ft`: warmup_linear 1000 / 20 000, peak 1e-4, eval every 500, patience 4 000.
A frozen teacher: `--frozen`. Teacher and students select checkpoints on **LAS only** (the shipped selector is tag 0.5 + LAS 0.25 + UAS 0.25).

**Caveat on the headroom gate.** Latin BERT and XLM-R were pretrained on text that includes the treebank works (Aquinas, Vulgate, Caesar, Cicero),
unlabelled. That inflates teacher dev/test LAS relative to what it would score on unseen Latin, so the gate can pass for a reason that does not help
the student on silver text from other works. Treat a margin under ~4 LAS with suspicion.

## Silver text (task 3): `build_la_silver.py`

Local (all already in `assets_vec/la_corpus/`, fetched by `scripts/fetch_la_corpus.sh`); **nothing needs downloading**:

| source | licence | measured leak (24-char normalised shingle, 250k candidate sentences) |
|---|---|---|
| Perseus canonical-latinLit, `-latN.xml` only | CC BY-SA 4.0 (`license.md` in the repo) | any 2.57 % (train 1.97, dev 0.13, test 0.48); 13 of 240 files over 2 % |
| Latin Library (cltk mirror) | Public Domain Mark 1.0 (`LICENSE.md`; per-text status not verified) | any 4.06 % (train 3.65, dev 0.29, test 0.27); 211 of 761 files over 2 % (Caesar BG 97-99 %, Cicero Att. 91-94 %, Gospels 77-85 %, Aquinas ST 16-29 %, Sallust 46 %, Ovid Met. 39 %, Petronius 19 %) |
| la.wikisource | CC BY-SA 4.0 | any 2.84 % (train 2.49, dev 0.25, test 0.25); 98 of 637 pages over 2 % |
| la.wikipedia (OFF by default) | CC BY-SA 4.0 | any 0.10 %, but modern encyclopaedic Latin, far from the treebanks |

`assets_vec/la_corpus.txt` (lower-cased, folded, no punctuation) and `corpus_la_tokens.txt` (the ITTB text itself) are not usable as silver.
Shorter windows over-fire on formulae: 16-char shingles flag 9-17 % per source (`logs/measure_leak.log` has 16/24/40).

Filters (all verified firing by `--selftest`, which builds its input from real gold sentences re-spelt as an edition would, `æ`, `v`/`j`, capitals):
orthography-normalised shingle exclusion against ALL of train/dev/test (NFD, macrons/breves off, ae/oe/æ/œ->e, j->i, v->u, y->i, h dropped, letters
only, so spacing, punctuation, the `-que` split and medieval spelling do not hide a leak); **whole-file drop when more than 2 % of its sentences hit**
(catches other recensions of a treebank work whose variant readings slip past the sentence test; this is what removed the Vulgate and Aquinas files);
exact duplicates; digits; non-Latin characters/Greek/English; length 4-50 words; Latin-ness gate; no final mark; a **post-tokenisation re-check** on the
tokens the student will see (it dropped 8 docs the first pass had passed); path exclusion `--exclude-regex 'aquinas|/bible/|Biblia|Vulgata|Thomas'`.
Profile: windows of 10 contiguous sentences kept only inside the 2nd-98th percentile of the punctuated gold windows (words/sent 7.4-25.5, commas/word
0.0235-0.1342); 30 % of kept windows (PROIEL's token share) are emitted punctuation-free (all punctuation tokens removed; words/sent 4.6-25.4), with the
source sentence breaks stored in SENT_START. Sentences are cut after `. ? ! ; :` like ITTB (abbreviations and Roman numerals protected). Tokenised with
`sud.LatinEncliticTokenizer.v1` (the released tokeniser, `-que` split; 18 661 `que` tokens in the output); orthography brought to the treebank's
(macrons/breves off, j->i, ligatures expanded; u/v left, the augmenter renders both).

**Result of the build run** (`logs/build_silver.log`, `silver/silver_words.spacy` + `.json`): 3 930 651 sentences examined, 40 804 dropped by shingle,
862 files dropped as editions of treebank works (214 161 sentences), 186 by path, 352 487 duplicates; **11 992 docs, 120 000 sentences, 1 977 573 tokens**
(3.4x the gold; Perseus 4 073 docs, Latin Library 5 206, Wikisource 2 713; 3 600 punctuation-free). A re-scan of the saved tokens finds the 8
residual hits that the post-tokenisation check now removes. Residual risk: a recension that differs by more than the normalisation absorbs and sits in a
file under 20 sentences or under 2 % hits can still pass; spot-check the sources by name.

## Commands, in order

```bash
PY=.venv/bin/python
# 0. (done, redo only if inputs change) corpus, labels, silver, configs
$PY distill/la/build_la_corpus_latest.py                      # -> corpus_la_ruled_20261031/ (CPU, 1 min)
$PY scripts/init_aug_labels.py distill/la/config_la_student.cfg distill/la/labels_la_ruled --code scripts/seg_code.py --passes 2 \
    --paths.train distill/la/corpus_la_ruled_20261031/la_ittbproiel-sud-train.relabeled_ext.macron.udep_ruled.spacy \
    --paths.dev distill/la/corpus_la_ruled_20261031/dev
$PY distill/la/build_la_silver.py --selftest
$PY distill/la/build_la_silver.py --measure --sources perseus,latin_library,wikisource,wikipedia --cap-per-source 250000
$PY distill/la/build_la_silver.py --out distill/la/silver/silver_words.spacy --sentences 120000 \
    --exclude-regex 'aquinas|/bible/|Biblia|Vulgata|Thomas'
$PY distill/la/make_la_teacher_config.py student distill/la/config_la_student.cfg
$PY distill/la/make_la_teacher_config.py teacher distill/la/config_la_teacher_ft.cfg                       # Latin BERT
$PY distill/la/make_la_teacher_config.py teacher distill/la/config_la_teacher_xlmr_ft.cfg --encoder xlmr-base

# 1. BASELINE FIRST (free, CPU): the headroom gate needs the student's dev LAS
RUNS="base 0" bash distill/la/run_la_distill.sh students      # base arm needs no silver
# 2. TEACHER (GPU pod; setup is the user's call): fine-tune, then the gate
bash distill/la/run_la_distill.sh teacher                     # prints teacher dev/test; require dev LAS >= student base + 3
# 3. label, then everything else
LABEL_GPU=1 bash distill/la/run_la_distill.sh label
bash distill/la/run_la_distill.sh students                    # six students (PAR=3 on CPU)
bash distill/la/run_la_distill.sh score                       # prints scores and applies decide.py
```

Rule, fixed in advance: distilled mean test LAS minus baseline mean >= +1.0 with every distilled seed above every baseline seed = real gain
(`decide.py`). The Latin seed spread on dev is ~0.3 mean abs, up to 0.8 (docs/latin.md), which is why three seeds are required.

## Cost (A40 at $0.59/h; estimates from the lzh figure of ~$1 per 20k steps, not measured for Latin)

| step | GPU time | cost |
|---|---|---|
| teacher, Latin BERT or XLM-R base, 20k steps | ~1.7 h | ~$1 |
| XLM-R large, 20k steps (if base teacher fails the gate) | ~5 h | ~$3 |
| labelling 1.98 M tokens | ~0.2 h | ~$0.1 |
| six students | CPU (free) or ~2 x 4 h at 4 concurrent | $0 or ~$5 |

## Licences and notices

The wheel is already CC BY-NC-SA 4.0 (ITTB, PROIEL and Perseus treebanks). Teacher weights are never shipped, so MIT notices for Latin BERT / XLM-R
are not owed by the wheel; labels transferred from them are the only trace. Silver text is CC BY-SA 4.0 (Perseus, Wikisource) or public domain (Latin
Library per its mark); training on it and shipping parser weights is the same position as the treebanks. CC BY-SA 4.0 is not formally compatible
with BY-NC-SA, so if the Perseus/Wikisource share is a concern, rebuild with `--sources latin_library` (Public Domain Mark) only.

## la-specific risks

* Silver lacks macrons, breves and the ITTB lower-case-initial / `u`-only conventions; the augmenter re-renders it, but macron styles are only seen
  in gold-derived text. Not fixable without `la_macronise` data (CC BY-SA/GPL, not bundled).
* All treebank works are excluded, so silver is the other classical and later authors in the three sources, not Aquinas, the Vulgate, Caesar or the Atticus letters; the student's weakest domains (ITTB
  scholastic, PROIEL verse) get no new text. A gain may show on Perseus but not on ITTB; look at per-treebank slices (`corpus_la_eval_slices` is on
  the old corpus, rebuild if needed).
* The teacher's tagger is irrelevant here (the shipped tagger is grafted from `training_la_xposwarm`); selection is LAS-only for that reason.
* The lemma-vector table (`scripts/la_lemmavec_96.npz`) was built from TRAIN lemmas only, so it is leak-free; keep it frozen for teacher and students.
* `scripts/sud_tinybert_embed.py` has uncommitted edits in the working tree (git status); `la_teacher_code.py` imports it, so pin the commit on the pod.
* If the teacher is not above the student by 3 dev LAS, stop: with a 586 k-token treebank the likeliest failure is that the CNN+lemma-vector student is
  already close to what a 12-layer encoder extracts from so little data.

## Smoke tests that were run (CPU, no downloads)

* `--selftest`: all filters fire; `--measure`: leak table above; full silver build; re-scan.
* `score_bare_la.py` on the shipped model: dev/test numbers above. `teacher_label_la.py` with the shipped model as stand-in on 30 silver docs (non-projectivity,
  forced breaks, udep share 3.2 %).
* `spacy train` of the student config on gold+labelled-silver for 60 steps: reads the mixed directory, frozen annotators reproduce the shipped
  POS 95.13 / MORPH 82.60 / LEMMA 93.36, loss falls. It exposed one bug, fixed: stored teacher TAGs outside the student's label file give `KeyError` on the first
  batch, so TAG is no longer saved.
