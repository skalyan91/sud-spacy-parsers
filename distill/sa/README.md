# Sanskrit teacher-to-student distillation: preparation (nothing here has been run on a pod)

Prepared 2026-10-31. No pods, no GPU, no LLM calls, nothing committed or uploaded, no existing file touched. Everything
is a new file under `distill/sa/`. Checks that were run are marked **ran**; everything else is **untested**.

## Verdict

The protocol applies mechanically, but **I expect the headroom gate to abort it**, so the script is built to stop there
cheaply. The decoder is not the obstacle (a student is just the shipped recipe trained on more labelled trees, and a
teacher is the same decoder with a stronger encoder). The obstacle is that no Sanskrit encoder I can find plays the role
SikuBERT played for lzh: a large model trained on a big, clean, in-domain corpus, in the script the treebank uses. My
estimate: P(teacher beats student by 3 dev LAS) about 0.2, P(a real distilled gain given that) about 0.5, so roughly 10 %
overall. The smallest informative experiment (below) costs nothing in teacher compute and should run first.

## 1. The corpus the shipped arm trains on, and a newer one

* `scripts/train_arcfactored.py` `LANGS["sa"]` names `corpus_sa_mwt_rl2/{train.csl_mwt.spacy, sa_vedic-sud-{dev,test}.relabeled_ext.csl_mwt.spacy}`.
  `training_sa_arcfactored_leakfree_s0/meta.json` (the 0.4.2 parser, "las" 56.69, "uas" 68.19) and `train_arcfactored_sa.log`
  agree: **50 deprel labels**, 21 647 train items, 2 709 test items. `package_sud.sh` `SA_BASE` is only the frozen upstream
  (`training_sa_mp2_sub_s1`, trained on `corpus_sa_mwt_rl2_norm_new`), which the arc-factored decoder reads for tok2vec,
  tagger, morphologiser and lemmatiser.
* Those `.spacy` files are **older than their own conllus**. `corpus_sa_mwt_rl2/*.spacy` is dated 17 Aug, the `.conllu` beside
  them 19 Aug, and the conllus carry **60 labels**: the subtype-preserving relabel (`mod@instr`, `comp:obl@goal`, ...). So the
  arc-factored arm trained on the subtype-collapsed generation, while the transition arm it replaced
  (`training_sa_mp2_sub_s1`) trained on the subtype-preserving one. **(ran)**
* Newer chain, no LLM needed: `corpus_sa_mwt_rl2_new` (19 Aug) and `_new_fix` (20 Aug) already exist. I rebuilt it from the
  conllus with `spacy convert ... -n 10` into **`distill/sa/corpus_rl2conllu_rebuild/`**; it is byte-identical (`cmp`) to
  `corpus_sa_mwt_rl2_new`, so the chain is reproducible. `_new_fix` differs from it in one token's MORPH. Nothing newer
  exists (git log, mtimes; `train.csl_mwt.reported.conllu`, 23 Aug, adds only the Reported MISC layer). **(ran)**
* **Token-level diff, rebuilt against shipped:** identical forms and identical heads everywhere; dependency labels differ on
  **8 249 / 163 308 train tokens (5.05 %)**, 1 134 / 23 862 dev (4.75 %), 975 / 20 619 test (4.73 %). Largest moves: `mod` to
  `mod@instr` 1 982, `comp:obl` to `comp:obl@goal` 1 713, `mod` to `mod@lmod` 1 240, `mod@tmod` 777, `mod@source` 732,
  `mod@manner` 658.
* **Consequence:** 56.7 cannot be the baseline. A model is scored in a different label space on the new corpus, and the
  shipped number was also selected by **test** LAS (`crit = las` in the loop; meta has no `dev_select`). `train_arcfactored.py`
  is modified and uncommitted in the working tree (the `student` branch), so even the code is not the code that produced 56.69.
  The baseline is re-measured here: 3 seeds, dev-selected, working-tree code, corpus passed explicitly (`run_sa_distill.sh`
  defaults `CORPUS` to the rebuild; hazard 2).

**Test sets (do not confuse them):**

| set | where | size | use |
|---|---|---|---|
| Vedic dev | `.../sa_vedic-sud-dev.relabeled_ext.csl_mwt.spacy` | 2 996 units, 23 862 tokens | **selection** (this protocol) |
| Vedic test | `.../sa_vedic-sud-test.relabeled_ext.csl_mwt.spacy` | 2 709 units, 20 619 tokens | **the decision number** (the 56.69 set) |
| UFAL clean holdout | `corpus_sa_ufal_holdout/` | 60 sentences, 494 tokens | secondary only (about 4 points of noise) |
| UFAL 230 | `corpus_sa_ufal_eval/`; the README/`metrics/release` figure (LAS 48.54, UAS 68.57) | 230 sentences, 1 843 tokens | **not held out**: `docs/sanskrit-bert-channel.md` found 170 of the 230 sentences inside the Vedic train split. Never quote it as evidence of a gain. |

## 2. Applicability, teacher, and what the student learns from

**What exists.** The decoder trains an encoder jointly (`--joint --bilstm`: hash embed with MORPH, then a thinc BiLSTM of
width 96), and the loop already back-propagates through a torch encoder wrapped by thinc (`bp_enc`; the lzh `student` path
does this). So a pretrained encoder can be fine-tuned inside the unchanged loop. What exists for Sanskrit is only a static,
lemma-averaged vector channel (`docs/sanskrit-bert-channel.md`).

**What the previous Sanskrit attempts measured** (the base rate for headroom): the SanskritBERT vector channel beat its
shuffled control (real signal) but moved Vedic test only +0.4 and **UFAL −2.0** (one seed, 3 of 10 epochs); masked-LM
pretraining of the decoder's own encoder on 46 k sentences was **−1.7 LAS** (3 seeds, |t| 4.29); Jev, reflex and Ollama
parsers were all far below the neural parser (0.35 to 0.63 UAS against 0.80). No previous self-training exists: `grep` over
`NEGATIVE-RESULTS.md` and `docs/` finds none. `assets_dcs_silver/pilot_balakanda` is not distillation silver in the lzh sense:
it is 76 Bālakāṇḍa chapters parsed by the **released student** with confidences (`scripts/annotate_dcs_epic.py`), i.e.
self-labelled, from the pilot of annotating the epics.

**Teacher design (new files; the shipped trainer is imported unedited).**
`sa_teacher_embed.py` registers `sud.SaHFTok2Vec.v1` (any `AutoModel`, learned layer mix, first-subword gather, IAST to
Devanagari before word-piece lookup for Devanagari-vocabulary models) and concatenates it beside the shipped
`MultiHashEmbedFeats` (which carries MORPH and so `Compound=Yes`), followed by the **same** BiLSTM, biaffine and all bias
channels. One variable changes: a pretrained encoder is also an input. `sa_arcfactored_wrap.py` patches `build_joint_embed`
and `thinc.api.LSTM`'s `nI` in-process. **(ran: plumbing only.)** `smoke_teacher_embed.py` builds a tiny random BERT
locally (no download) and checks output shapes, the transliteration, and that a gradient reaches the encoder through
thinc. The full teacher path (a real model, `--teacher`, 10 epochs) is **untested**: it needs a download.

Teacher command (what `run_sa_distill.sh` runs per seed):

```
python distill/sa/sa_arcfactored_wrap.py --corpus-train T --corpus-dev D --corpus-test D --teacher tanuj437/SanskritBERT --teacher-width 256 -- \
  --lang sa --joint --bilstm --joint-label --agreement --direction --pos --lemvec --feat --presegment \
  --batch 32 --dropout 0.2 --decay 0.95 --epochs 10 --seed S --save out/teacher_sS
```

**Candidates** (Hub metadata read via the API; no weights downloaded; model cards are the source for every licence below):

| model | licence | notes |
|---|---|---|
| `tanuj437/SanskritBERT` | Apache-2.0 (card) | 6 layers, 256-d; the Hub reports 35.8 M parameters (the earlier note said 15 M). Devanagari vocabulary; 33 % [UNK] on our text after transliteration. Corpus "general literature, wikis, classical texts": contamination unknowable. Already used for the static channel. Pilot first because it is cheap. |
| `google/muril-base-cased` | Apache-2.0 | 12 layers, 17 Indian languages **including Sanskrit** (card); Sanskrit is a sliver of the data. Devanagari. |
| `ai4bharat/IndicBERTv2-MLM-only` | MIT | `san_Deva` among 23 languages. Devanagari. |
| `FacebookAI/xlm-roberta-base` | MIT | Sanskrit only through CC100 `sa`, very small. |
| `yzk/roberta-vedic-sanskrit-iso-base` | CC BY 4.0 | Vedic, ISO romanisation; 66.6 M. **Vedic text is DCS/VTB text**, so it may have seen our test; and needs an ISO 15919 mapping that does not exist here. Not wired. |
| `Matej/bert-base-buddhist-sanskrit-v2` | card says MIT; Hub licence field empty | Buddhist Sanskrit, pretrained on a "Sanskrit reference corpus" (probably DCS-heavy): leak risk. Licence **not confirmed**. |
| `buddhist-nlp/byt5-sanskrit`, `chronbmm/*` | **none stated** | cannot be used until a licence is confirmed. |
| ByT5 / CANINE | Apache-2.0 | read IAST bytes without transliteration, but need character-to-word pooling and an encoder-only mode (ByT5) that I did not write. |

**Teacher output.** Hard Chu-Liu trees as gold, one root per sentence (the student trains per sentence under
`--presegment`; the shipped decoder returns a forest, and **I measured 35 % of 300 DCS lines coming back with 2 to 3 roots**,
which would be cut into fragments. `--label` therefore chooses the best single-root tree), with a per-sentence minimum
head-confidence so a threshold can be ablated (`--min-conf` in the mix step). Soft head distributions would need a new loss
(`train_arcfactored.softmax_ce` is hard-label), so that is deferred. **(ran)**: the labeller was run end to end with the
shipped 0.4.2 checkpoint on 300 DCS lines (all single-root; its UAS against the placeholder tree is meaningless). It reads the
silver through the unchanged eval path, so it does not need the HF model, only the checkpoint.

### Headroom gate (explicit, cheap, and fixed in advance)

Stage 0 (about 2 CPU-hours, no pod): `TFLAGS="--teacher-width 256 --teacher-freeze" EPOCHS=3`, seed 0, student against teacher
on dev. Continue only if frozen-teacher dev LAS >= student dev LAS + 1.0 at the same epochs.
Stage 1 (the real gate, `STAGE=gate`): student x3 seeds and teacher x3 seeds, the release recipe, 10 epochs, dev-selected,
same corpus. Seeds because the shipped number is seed 0 of five with sd 0.51 (mean 56.67), and the UFAL set swings 10 points.

* PASS: mean teacher dev LAS >= mean student dev LAS **+ 3.0**, and the lowest teacher seed >= the highest student seed + 1.0.
* **ABORT** otherwise (`report_sa.py gate` exits 3; `run_sa_distill.sh` stops). Do not label silver, do not train students, do
  not try a bigger encoder "to be sure": go to the experiment below. A teacher worse than +3 cannot label better than the
  noise floor of a student with 0.5 sd.
* Decision after a PASS (unchanged from lzh): distilled mean test LAS minus baseline mean >= **+1.0** and every distilled seed
  above every baseline seed. The test is the Vedic test above, selected on dev.

## 3. Silver text

**Local.** DCS conllu (CC BY 4.0), `assets_dcs/dcs/data/conllu/files/`: 15 900 files, **754 726 sentences**, no dependency
annotation (`corpus_sa_tokens.txt` and `corpus_sa_lemmas.txt` are the same 754 726 lines flattened; `data_samhita/` is
CSLiser training data from DCS and Vedic). Only DCS is a new-text source: UFAL and Vedic are the gold; `assets_epic_translations`
is English (Griffith).
**Downloadable, not downloaded, licences unverified in this session:** GRETIL (per-text terms; many are for research use),
Sanskrit Wikisource and Sanskrit Wikipedia (CC BY-SA), SARIT (mixed). The UFAL source is Wikisource Pañcatantra, so any
Wikisource silver will contain the UFAL test text and **only** the text-shingle layer protects against it.

**Measured leak (ran, `silver_leak_measurement.json`, 2 minutes).**
* The Vedic treebank **is** DCS text: **27 241** DCS sentences carry an `OccId` that occurs in the gold, covering
  **2 994 of 2 996 dev and 2 702 of 2 709 test sentences** and 21 545 train. The 10.7 % verbatim figure in
  `NEGATIVE-RESULTS.md` compares surface strings, and the gold units are clause-sized, so it badly understates this.
* Text shingles alone (letters-only, surface + unsandhied + joined forms) would miss test/dev sentences that the `OccId` join
  catches: at 24 letters 41 test + 48 dev, at 16 letters 16 + 21, at 12 letters 9 + 7. The cost is the share of the remaining
  DCS (parallel passages and mantra repeats) dropped: 21.8 % at 12, **6.4 % at 16**, 2.6 % at 24, 1.8 % at 32. Default is
  16 letters (about 2 to 3 words). lzh's 10 characters is about 10 words of Chinese, so its length does not transfer: 10
  letters here is barely over one word and would delete formulae. A key shorter than the shingle is compared whole.
* The UFAL 230 sentences share no 16-letter shingle with any DCS sentence (0 hits at 16 and at 24): DCS has no Pañcatantra,
  and UFAL has no `OccId` or `Unsandhied`, so it is protected by the text layers alone.
* After every filter at the default settings, **640 720 of 754 726 sentences survive** (dropped: 26 328 `OccId`, 36 475
  shingle, 8 615 exact, 38 011 duplicate, 3 441 length, 1 136 script).

**Profile filter** (measured from the gold, as lzh's pause-mark lesson demands): the gold units average 6.6 whitespace words
(p1 1, p50 5, p99 27); DCS `# text` has no danda in any of the 754 726 lines and the gold has no PUNCT either, so there is no
pause-mark profile to match; the alphabet is the IAST set the gold uses (rare stray glyphs dropped by a count of at least 20);
a per-work cap (10 %) stops the Mahābhārata (168 k sentences) and Rāmāyaṇa from being the whole silver set. The length window
is weak (it keeps nearly everything), so the genre mix is the real profile risk and is printed in `silver_report.json`.

**Tokeniser.** Two arms, `--tokens`:
* `dcs` (recommended first): DCS's own gold padapāṭha tokens (members of a multiword token unsandhied, standalone tokens
  sandhied, the `csl_mwt` convention). No tokeniser noise, and the score is on gold tokens. `Compound=Yes` is approximated from
  DCS's `Case=Cpd`, and the MORPH is never written empty (unset and empty are different inputs). In `train_arcfactored`
  `make_plain` rebuilds each doc from words only, so this MORPH is not even read.
* `released`: the shipped `sa.SanskritInputTokenizer.v3` on the raw sandhied line, one sentence per call (the lzh protocol,
  and what deployment sees). Its end-to-end token F is about 0.87, so the teacher would label a tokenisation that is wrong
  about one token in eight; keep it for a second arm.
Load it standalone, from any directory: `spacy.load("sa_sud_vedic_ufal_dcs")` then `nlp.tokenizer(text)` **(ran from a
scratch directory)**. Do **not** put `scripts/` on `sys.path` first: the wheel then collides with the repo copies of
`sud_arcfactored_parser` (E004; my first build did exactly that, so the builder loads `conllu_misc` by path). The full
pipeline additionally needs `pip install vidyut` and `VIDYUT_DATA=<dir>/vidyut-data/kosha`, or `sud_analyser_embed` raises.

`build_sa_silver.py selftest` proves each filter fires **(ran)**: an exact copy, a re-spaced, hyphenated, ṁ copy, a
different-sandhi copy found through the unsandhied form, an `OccId`-only match with rewritten text, an avagraha-dropped copy,
a long shared quotation inside a new sentence, the script filter; and that a novel line and a sub-shingle formula survive.

## 4. Why I expect the gate to fail, and what to run instead

1. The students' errors look like annotation convention, not lexical capacity: UAS 68 against LAS 57, rare subtype labels, and
   a 0.5 seed sd. An encoder cannot supply a convention it has not been shown 160 k tokens of.
2. The one pretrained signal tried helped only the register it was trained on and hurt UFAL.
3. The strong Sanskrit-specific models are unlicensed, tiny, or likely trained on DCS (our test is DCS text).
4. Silver quantity is not the constraint (640 k clean sentences); label quality is.

**Smallest informative experiment (no teacher, CPU only, about 6 runs):** the learning curve of the shipped recipe on the
rebuilt corpus: 50 % and 100 % of the gold train, 3 seeds each, dev-selected. If doubling the gold gives under +1.0 dev LAS,
no pseudo-labelled silver of teacher quality can help, and this closes the question for the price of the CPU hours. If it
gives +2 or more, the second cheapest test is **self-training** (the student labels DCS-gold-token silver, mixed 1:1), which
needs no teacher and is exactly what `STAGE=label` does with the student checkpoint instead of a teacher.
Separately, **retrain the baseline on the subtype-preserving corpus**: 5 % of its labels changed, it matches the generation the
transition arm used, and nobody has measured the arc-factored decoder on it.

## Blockers and cautions

* The HF teacher path is untested end to end (no download). Expect to debug the first real `--teacher` run; tokenizers differ
  (`cls_token_id` is `<s>` for XLM-R and MuRIL-style models).
* CPU-bound: about 30 min per epoch on the Mac (`docs/sanskrit-bert-channel.md`). A pod's GPU speeds the encoder only. The
  `skmm` Mac mini (12 cores, usually idle) fits the student runs; 20 000 silver sentences roughly double the epoch time.
* Hazards: 1 and 8 are not engaged (nothing ships); 2 (the stale `LANGS["sa"]` corpus) is handled by an explicit default;
  4 (host paths): the teacher's `model_path` is a host path and must never reach a wheel; 11: a gold-token bare-decoder gain is
  not a release claim, re-run `scripts/eval_sa_raw.py` end to end before anything ships.
* Untracked output left behind: `silver_sa_smoke/` and `silver_sa_smoke_dcs/` (300 to 400 sentences each; delete freely), and
  `silver_leak_measurement.json`.

## Files

`build_sa_silver.py` (measure / build / selftest), `sa_teacher_embed.py`, `smoke_teacher_embed.py`,
`sa_arcfactored_wrap.py` (corpus override, teacher, labeller, mix), `report_sa.py` (gate and decision rules),
`run_sa_distill.sh` (STAGE=silver|gate|label|final|all), `corpus_rl2conllu_rebuild/` (+ `PROVENANCE.txt`),
`silver_leak_measurement.json`, `silver_sa_smoke*/`.
