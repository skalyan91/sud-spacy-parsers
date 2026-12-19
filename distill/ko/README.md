# ko teacher-to-student distillation (prepared, NOT run)

Protocol is the lzh one (`scripts/run_lzh_distill.sh`): fine-tuned teacher must beat the student by >= 3 dev LAS;
teacher labels clean silver text; six students (gold-only vs gold+silver, seeds 0-2); real gain = mean test LAS
+1.0 with every distilled seed above every baseline seed. Nothing here has been run on a pod, committed or
uploaded. Everything below marked "measured" was measured locally on the Mac, CPU only, no LLM.

## 1. The corpus

The shipped ko 0.3.1 parser arm is `training_ko_analyser_bert_h256_s0` (stacked by `AN=anbert ... build_ko_release.sh altstack|senter`
into `training_ko_anbert_senter/model-best`, which `package_sud.sh ko` now names by default; CLAUDE.md's "pre-ANALYSER default"
remark is stale, the working-tree edit of 2026-10-29 fixed it). Its `config.cfg` names:

    train = corpus_ko_eojeol/ko_gsd-sud-train.relabeled_ext.spacy     (4 400 sentences, 56 687 tokens)
    dev   = corpus_ko_eojeol/ko_gsd-sud-dev.relabeled_ext.spacy       (950 / 11 958)
    test  = corpus_ko_eojeol/ko_gsd-sud-test.relabeled_ext.spacy      (989 / 11 677)

Single-sentence `spacy.Corpus.v1`, `gold_preproc = true`. **Use exactly these paths for every arm.** Verified (measured):
a fresh `spacy convert -n 10` of `assets_ko/SUD_Korean-GSD/ko_gsd-sud-{train,dev,test}.relabeled_ext.conllu` reproduces them with
0 differing tokens on all columns (`diff_ko_corpora.py`), so the corpus is reproducible from the CoNLL-U.

Newer annotation: only `*.relabeled_ext.udep_ruled.conllu` (rule-decided residual `udep`, no LLM; commit 3023482, written 13 minutes
after the `.spacy` corpus, never rebuilt for ko because `retrain_udep_ruled.sh` skipped ko). Rebuilt without any LLM call into the NEW
directory `distill/ko/corpus_ko_eojeol_udepruled/`. Token-level diff against the shipped corpus: **12 tokens of 80 322** differ
(train 9, dev 2, test 1), all `dep` only, all `중` (ADP, NNB) `udep` -> `mod`. Immaterial; NOT used by the experiment (it would break
comparability with the 0.3.1 figures). English-only rulings (`relabel_vnrulings`, `resolve_udep`, `fix_verb_agreement`) do not touch ko.
No LLM-dependent newer chain exists for ko.

## 2. Student and teacher

Student (`configs/config_ko_analyser_bert_h256.cfg`, unmodified): `sud.TinyBertPlusHash.v1` = frozen `models/ko_bert_small`
(lassl/bert-ko-small, 12L-256D, vocab 51 200, cased, Apache-2.0) with learned 13-layer mix, beside a hash CNN whose embed is
`sud.KoAnalyserEmbed.v1` (mecab-ko First/Last morpheme hashes + tagset multi-hot); tagger + `TransitionBasedParser.v2` hidden 256;
listener width 352. Measured by `score_ko.py` (reproduces `metrics/ko/metrics_ko_analyser_bert_h256_s0_gp.json` exactly):

| gold tokens, single sentence | dev UAS/LAS | test UAS/LAS | TAG |
|---|---|---|---|
| bare student, float32 arm | 80.07 / **74.21** | 82.99 / **77.89** | 87.2 / 89.3 |
| test, seen eojeol (6 158 tok) / unseen (4 026, 34.5 %) | | LAS 80.63 / 73.60 | TAG 97.9 / 72.2 |

(The shipped float16 wheel reads 77.79 on the whole pipeline; compare the experiment to 77.89.) Dev is 3.7 LAS harder than test.
**Headroom gate: teacher dev LAS >= 77.2** (74.21 + 3).

Teacher: `make_ko_teacher_config.py` -> `config_ko_teacher_ft.cfg`. Identical to the student config except the encoder
(**klue/bert-base**, 12L-768D, vocab 32 000, fine-tuned, `freeze = false`), listener width 864, and the fine-tune optimiser
(warmup_linear 1000/20000, 1e-4). The **analyser channel is kept** so the teacher and student read the same input and any gap is the
encoder's (the channel alone is worth +16.85 LAS, `docs/korean.md`). Validated (measured): thinc `Config(interpolate=False)` parses;
`spacy debug config` valid; a 3-step `spacy train` with a throwaway random 2-layer 768-D BERT (deleted) initialised and ran end to
end through the analyser. Only weights were absent. Why klue/bert-base: Korean-native vocabulary, `model_type: bert` (the
`_BertMix` wrapper loads `BertModel`; klue/roberta-* is `model_type: roberta` with shifted position ids and would load wrongly).
Cased/uncased is not stated on the model card: check `tokenizer_config.json` `do_lower_case` after download (`sud_tinybert_infer`
casing only matters at seal time, not here). Its vocabulary came from mecab-ko morpheme pre-tokenisation but the HF tokenizer sees
eojeol; that mismatch is the same as for any HF use and is accepted.

**Licence (model card, fetched 2026-10-31): CC BY-SA 4.0** (pretraining text listed: MODU, CC-100-Kor, NAMUWIKI, NEWSCRAWL,
PETITION; their terms are NOT confirmed here, and NAMUWIKI is itself NC-SA). The teacher is never shipped; its labels shape the student
wheel, which is already CC BY-SA 4.0. Record the teacher's name, licence and URL in `NOTICE/` of any wheel trained on its labels.

## 3. Silver text

Local, no download (`build_ko_silver.py --sources`): the SUD v2.18 treebanks other than GSD, read for `# text =` only.
After all filters (measured, full run): kaist 25 630 of 27 363, ksl 14 190 of 17 369, littleprince 830 of 1 551, pud 940 of 1 000;
default `--sources kaist,pud` gives about 26.5 k sentences (~6x the gold train sentences); all four give 41 590 sentences,
482 555 tokens (8.5x gold train tokens). KSL is simple learner text (991 internal duplicates): opt-in. Licences: Kaist, KSL,
LittlePrince CC BY-SA 4.0; PUD CC BY-SA 3.0 (Wikipedia/news text, so a 3.0 -> 4.0 question for the wheel: unresolved, drop PUD if in doubt).
To reach lzh's 120 k you must download, via `--text FILE` (one paragraph per line; the builder splits sentences): Korean Wikipedia
dump (CC BY-SA 4.0 + GFDL; closest match to GSD's wiki part); Leipzig Corpora news (CC BY); CC-100 ko / OSCAR (Common Crawl terms,
underlying copyright untouched); NIKL Modu (registration, redistribution restricted); AI Hub (Korean residents only). Not verified.

Tokenisation: the released ko tokeniser is spaCy's rule `Tokenizer` (config `nlp.tokenizer`, eojeol + punctuation rules), loaded from the
pipeline dir with all components excluded. The analyser pass the parser needs happens inside the pipeline at label time, not at silver time.

**Shingle = 12 syllables** (letters/digits only, spaces and marks stripped). Measured hit rate on all gold train+dev+test:

| n | 6 | 8 | 10 | 12 | 14 | 16+ |
|---|---|---|---|---|---|---|
| kaist | 20.43 % | 1.39 | 0.11 | **0.02** | 0.00 | 0.00 |
| ksl / pud / littleprince at 12 | 0.02 / 0.00 / 0.00 | | | | | |

12 is the shortest length on the plateau (10 syllables is only 2-3 eojeol and still catches collocations). Note GSD itself leaks:
dev+test sentences sharing a shingle with TRAIN: 38.2 % (n=6), 9.9 % (10), 8.3 % (12), **5.7 % (20)**, so about 6 % of the test set is
near-duplicate of training text and flatters every arm equally.

Gold profile (train, measured, written to `<out>.profile.json`): tokens/sentence 2-44 (p1-p99); sentence-final mark on only **70.8 %**
(so the final-mark filter stays off: it applies only when gold rate >= 90 %); commas <= 4; Hangul >= 63 % of letters; hanja <= 8.6 %;
digits <= 22.9 %; Latin <= 36.4 %; analyser-silent tokens 0 % (so any silent token rejects the sentence, which never fired on real data,
and is unproven); 540 distinct non-Hangul characters (anything else is rejected); window of 10: 7.2-21.2 tokens and 0-1.2 commas per sentence.
`test_ko_silver.py` proves the gold-overlap, duplicate, character/URL, unbalanced, length, script-mix and window filters fire on
a synthetic file (final-mark, comma, multi-sentence and analyser-silent filters are not exercised by it).

## 4. Scripts: unchanged or replaced

- `scripts/score_bare_lzh.py`: **not reusable** (scores whole multi-sentence docs; the ko arm is single-sentence with a separate senter). Replaced by `score_ko.py` (gold_preproc reader, punct excluded, seen/unseen split).
- `scripts/teacher_label_lzh.py`: would run, but keeps docs the teacher splits; replaced by `teacher_label_ko.py` (one root, refuses without mecab-ko). Smoke-tested with the student as stand-in teacher on 200 silver docs.
- Code entry point: `scripts/lzh_siku_code.py` (seg_code registers `sud.KoAnalyserEmbed.v1` and `GoldTokCorpus`; it also registers `sud.TinyBertPlusHash.v1`). Needs `MECAB_PATH` on the Mac; on the pod `python-mecab-ko`.
- **LR quirk found in the lzh recipe**: the student config's `warmup_linear` has `total_steps = 20000` and the rate is exactly 0 after it (checked), so `--training.max_steps 40000` alone trains nothing after step 20 000. `run_ko_distill.sh` also sets `--training.optimizer.learn_rate.total_steps $STEPS` for both arms.

## 5. Commands, in order

Mac (done once / repeatable):

    export MECAB_PATH=/opt/homebrew/lib/libmecab.dylib
    .venv/bin/python distill/ko/make_ko_teacher_config.py
    .venv/bin/python distill/ko/test_ko_silver.py <scratch dir>
    .venv/bin/python distill/ko/build_ko_silver.py --out distill/ko/silver/silver_words.spacy --sources kaist,pud [--text wiki.txt] --sentences 120000

Pod (RunPod A40, Ubuntu 24.04; repo at /workspace/sud with `corpus_ko_eojeol/`, `models/ko_bert_small/`, `scripts/`, `configs/`,
`distill/ko/`, `silver_ko/silver_words.spacy`; venv as for lzh with spaCy 3.8.14, thinc 8.3.13, torch, transformers, cupy for CUDA):

    pip install python-mecab-ko                       # vendors mecab-ko + mecab-ko-dic; no apt package exists. pip wheels for linux
                                                      # py3.12 not verified here; fallback is building mecab-ko + mecab-ko-dic from source
    huggingface-cli download klue/bert-base --local-dir models/klue_bert_base
    python -c "import sys; sys.path.insert(0,'scripts'); import ko_analyser as k; print(k.backend_name(), k.analyse('잡스는'))"
    # expect [('잡스','NNP'),('는','JX')]; fingerprint compares the DICTIONARY half only (natto vs python-mecab-ko agree on 100.00 % of tag
    # sequences and 99.99 % of first-morpheme keys, scripts/check_ko_backends.py)
    # GPU smoke first (the analyser extractors have only ever run on CPU): 50 steps with --gpu-id 0 and --training.max_steps 50
    TEACHER=1 bash distill/ko/run_ko_distill.sh       # teacher + dev/test score; read the headroom gate; stop if dev LAS < 77.2
    bash distill/ko/run_ko_distill.sh                 # label silver, six students, scores
    .venv/bin/python distill/ko/summarise_ko.py       # decision rule

Cost (A40 $0.59/h; estimates, not measurements): teacher 20 k steps ~1.5-3 h = $1-2; labelling 26-120 k sentences ~10-20 min;
six students, four at once, two waves ~4-6 h each = $5-8; total about $7-12. The ko analyser is a Python call per token, so
the pod needs >= 8 vCPUs; time 300 steps before committing to the full runs.

## 6. Risks and licences to record in NOTICE/

- Licences: klue/bert-base CC BY-SA 4.0; lassl/bert-ko-small Apache-2.0 (already in the wheel); silver sources as in section 3.
- Unseen eojeol (34.5 % of test, 29.6 LAS lower in the old arm, 7.0 lower now): gains should concentrate there; `score_ko.py` reports the slice. The frozen small encoder + analyser channel already closes much of that gap, which limits what the teacher can add.
- Annotation noise propagates: the teacher learns the LLM-assisted `comp:obl`/`mod` relabel of GSD and the silver inherits its errors.
- Test comparability: gp, single-sentence, float32 arm 77.89 (wheel 77.79; raw end-to-end 75.09 is a different regime). About 6 % of test shares text with train.
- Pod analyser is python-mecab-ko, the shipped student was trained under natto-py; base and distilled arms are both retrained on the pod, so compare them only to each other (their baseline mean may differ from 77.89).
- Silver differs from GSD: terminal mark nearly always present (GSD 70.8 %), news/literature register, some KAIST lines have glued eojeol.
- Adopting a winner means rebuilding the chain (parser listens to `tok2vec`; senter, morphologiser, lemmatiser, tagger have own encoders) and re-measuring the MISC layer (hazard 5); ko ships none.
- Single-seed baselines elsewhere in this repo; here 3 seeds per arm, as in lzh.
