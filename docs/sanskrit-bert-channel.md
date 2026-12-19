# Sanskrit-BERT contextual-vector channel for the arc-factored decoder (EXPLORATORY, unreleased)

⚠ **Every arm here ran on bare-word docs, without NORM or `Compound`** (`sanskrit.md`, "Which parser"): internally fair, but
not evidence about a parser with correct inputs.

**Status: draft, uncommitted.** Everything in this file lives in new scripts/directories
(`scripts/build_sa_bertvec.py`, `scripts/seal_sa_arcfactored_bertvec.py`,
`scripts/eval_sa_arcfactored_bertvec.py`, `training_sa_arcfactored_bertvec_{baseline,real,shuf}/`,
`scripts/sa_bertvec_96{,_shuf}.npz`). No released arm, corpus, or existing script was modified
except three shared library files extended in a strictly additive, off-by-default way (see
"What was changed" below). Not packaged. `NEGATIVE-RESULTS.md`-style honesty applies throughout:
this is written to be readable as a negative result, not to be read as a win.

## The question this was built to answer

The sa arc-factored decoder (`docs/sanskrit.md`, `CLAUDE.md`'s sa v0.4.x history) is dramatically
weaker on **UFAL** (classical prose — Pañcatantra-style narrative, the register genuinely closest to
the Rāmāyaṇa/Mahābhārata epics, the actual downstream target) than on **Vedic** (hymn/liturgical
register, the bulk of the training data). The released README figure is UAS 52.2 / LAS 37.3 on a
1843-token UFAL test (non-relabelled, and — see below — partly a training-set leak for this
decoder); this session's own clean, relabelled, leak-free 494-token UFAL holdout is the number that
actually matters here. Does a **contextual** Sanskrit-BERT vector, added as a new bias channel
exactly like the existing `lemvec` channel, close any of that Vedic-vs-classical-register gap? That
is the only question this experiment is worth asking — NOT whether it improves the Vedic number,
which is already the easy case.

## Model selection: two of three candidates were unusable

| candidate | outcome |
|---|---|
| `rajratnpranesh/DCS_sanskrit_bert` (originally proposed) | Loads without error. **Degenerate**: verified directly that every position of every sentence returns the IDENTICAL hidden-state vector (cosine similarity 1.000 between unrelated words in the same sentence, and between sentences — not just same-word repeats). No information could flow through it. Its model card is essentially empty (404 on `README.md`), consistent with "~53 downloads" and a broken upload. **Discarded.** |
| `tanuj437/sanskrit-bert-pos` | Fails to load as a plain encoder: its checkpoint's parameter names (`base.bert.*`, task-head-wrapped) don't match `BertModel`'s (`encoder.*`, `embeddings.*`) at all — confirmed by reading the transformers load report, not just catching an exception. Every real weight is reported MISSING; nothing transfers. **Unusable via `AutoModel`, discarded.** |
| `tanuj437/SanskritBERT` | Loads cleanly (only the MLM head and pooler are the expected extra/missing keys — the encoder body matches). **Used.** 6 layers, hidden 256, vocab 64,000, ~15M params, Apache-2.0. |

Its tokenizer's bundled `tokenizer.json` fails to load under this project's `tokenizers` version
(`TypeError: argument 'special_tokens': ...`) via `AutoTokenizer`, fast or slow, in both directions;
forcing the concrete `BertTokenizer` class (reads `vocab.txt` directly) works.

**The model's vocabulary is Devanagari, not IAST.** Checking it directly: 284/64,004 vocab entries
contain even a Latin character, and those are almost all raw byte-fallback tokens (`<0xC0>`, ...),
not real IAST wordpieces. Feeding it this project's IAST treebank text directly — the first version
of this pass — reproduced the DCS-model failure signature: every word tokenized to a single
`[UNK]`, and the "contextual" vectors that came out were contextualized-UNK vectors, not lexical
ones (cosine 1.000 between unrelated words again). Transliterating IAST → Devanagari with
`scripts/sa_devanagari.to_devanagari` (already shipped for the `sa_deva` output component) before
tokenizing fixed this: re-running the same plausibility check, same-word repeats now cluster tighter
(cos ≈ 0.65 for repeated "aham") than distinct words (≈ 0.35–0.67, noisy but separated, not pinned at
1.000), and the token-level UNK rate on real sentences drops from ~100% to ~33% (still substantial —
oblique/sandhi-fused forms with visarga or conjunct clusters often have no matching wordpiece — but
no longer wholesale). This is a **basic plausibility check**, not a rigorous probe, per the task's
own scope — good enough to trust the signal is real and lexical, not good enough to claim the model
is strong. A 15M-parameter, 6-layer model trained on an unspecified general corpus is a modest
instrument.

## The leak caveat — read this before trusting any positive number below

Two **separate** leak concerns apply here, and they must not be conflated:

1. **The vector-BUILDING pass (ours, controllable).** `scripts/build_sa_bertvec.py` encodes only
   the **train** splits (Vedic train, which already folds in the UFAL train half — verified by
   sent_id — plus the standalone UFAL train file) — never Vedic dev/test, never the UFAL held-out
   test. This part follows `build_lzh_sikubert_vectors.py`'s own leak-free discipline exactly.
2. **The model's OWN pretraining corpus (NOT controllable, NOT fully knowable).** `tanuj437/
   SanskritBERT`'s model card says only "a corpus of Sanskrit texts including general literature,
   wikis, and classical texts" — no named corpus, so unlike `DCS_sanskrit_bert` (whose ~10.7%
   documented DCS/held-out overlap is `NEGATIVE-RESULTS.md`'s own number), there is no specific,
   quantifiable overlap figure to report. **"Unknown" is not "zero."** Pañcatantra-style narrative
   and well-known Vedic hymns are exactly the kind of text a "general literature + classical texts"
   scrape would plausibly include. This is a real, unremovable ceiling on every positive-looking
   number in this file, stated here once and not repeated as a footnote each time — read every UFAL
   number below with this in mind. (It happens to matter less here than it would have for
   `DCS_sanskrit_bert`, precisely because that model turned out to be unusable and was replaced —
   but the caveat transfers to whatever model is actually used, and is not resolved by the
   replacement.)

Symmetric with `docs/chinese-family.md`'s own stated ceiling on the SikuBERT channel: "that is a
ceiling on every figure this table produces, and it is stated in docs." Same rule, same honesty.

## Vector table (`scripts/build_sa_bertvec.py`)

Follows `build_lzh_sikubert_vectors.py`'s recipe with two adaptations forced by the language and by
this project's existing sa convention (both explained in the script's own docstring, read that
first): **keyed by LEMMA** (matching `lemvec`/`lemvec_dep`'s own `t.lemma_ or t.text` lookup, not
by character/surface form the way lzh's channel is), and emitted as the project's `.npz
{keys, vectors}` schema (matching `sa_lemmavec_96.npz`/`la_lemmavec_96.npz` directly), not a spaCy
static-vector `.vec` text file.

- **Corpus encoded**: Vedic train (`corpus_sa_mwt_rl2/train.csl_mwt.conllu`, 21,647 sentences,
  already includes the UFAL train half) + the standalone UFAL train file — leak-free by
  construction (see above), 21,817 sentences total.
- **Coverage**: 13,349 distinct lemmas across every sa split (Vedic train+dev+test, UFAL
  train+test). 11,951 (89.5%) got a real contextual average from the encoding pass; 172 more came
  from the embedding-table fallback (mean of the lemma's own Devanagari-transliterated WordPiece
  input embeddings, for lemmas absent from the encoding corpus — mirrors lzh's per-character
  fallback, generalized to per-lemma subword pooling); 1,226 (9.2%) were dropped entirely (every
  wordpiece an [UNK]) rather than given a fabricated zero row, matching
  `build_lzh_sikubert_vectors.py`'s own "no SikuBERT row at all: emit nothing" rule.
- **PCA**: 256 → 96 dims (matching the project's `sa_lemmavec_96.npz` convention), 86.3% of
  variance retained.
- **Shuffled control**: `scripts/sa_bertvec_96_shuf.npz` — identical keys, identical row norms,
  identical parameter count, the type↔row correspondence destroyed by permutation. Built by
  permuting the REAL table (never by re-encoding), exactly as `build_lzh_sikubert_vectors.py`
  requires, so no run-to-run difference between the two tables can leak into "the control."
  ⚠ **Bug found and fixed while building this**: the first version of the `--shuffle --from-npz`
  path indexed `npz_file["vectors"]` inside a per-row Python loop; `NpzFile.__getitem__`
  re-decompresses the WHOLE member on every access (no caching), so this was O(n²) in the row
  count — ~12,000 rows made it look hung (minutes of CPU with no output) rather than the <1s it
  should take. Fixed by reading each array out of the `NpzFile` exactly once.
- **No DCS raw-text slice was added.** The task allowed a "modest, clearly-scoped slice" if it
  would add real type coverage; at 89.5% direct contextual coverage plus a working fallback for
  almost all the remainder (only 9.2% dropped, and those are the hardest, most OOV forms a small
  Devanagari-wordpiece vocabulary was always going to lose), the marginal coverage a bounded DCS
  slice would add did not look worth standing up a DCS-raw-text extraction pipeline for. Recorded
  as a scope decision, not a finding.

## Architecture (`bertvec` channel)

Threaded through exactly like `lemvec` — literally a structural clone, kept as its own parameter and
its own gate rather than merged into `lemvec`, so a checkpoint can carry either, both, or neither
independently, and so the ablation this channel exists to run (real vs. shuffled-control `bertvec`,
`lemvec` held fixed either way) isolates exactly one input:

- `scripts/sud_joint_biaffine.py`: `JointBiaffine` gains `n_bertvec_dim`/`self.p["bertvec"]`
  (HEAD-side, `dlin1`-shaped, continuous — same derivation as `lemvec`, verified with its own
  finite-difference gradient check, not assumed correct by analogy: `worst relative error 3.19e-07`
  in isolation, and the full-featured combined check (all ten channels at once, 5 seeds) still
  passes at the project's existing `5e-4` bar).
- `scripts/train_arcfactored.py`: `LANGS["sa"]["bertvec_table"]`, `--bertvec` /
  `--bertvec-shuffled` CLI flags (the latter swaps in the `_shuf.npz` filename), `bertvec_tr`/
  `bertvec_te` precompute reusing the existing `lemma_vecs()` helper unchanged (it already takes
  an arbitrary table path), threaded through the training loop and per-epoch eval loop, recorded in
  `meta.json` (`bertvec`, `bertvec_table`, `bertvec_shuffled`).
- `scripts/sud_arcfactored_parser.py`: `_decode` gains the `bertvec` term; a NEW `_bert_vecs()`
  method reads a SEPARATE sealed table (`self._bertvec_idx`/`_bertvec_V`, own `bertvec.npz` file) —
  never confused with `_lemvec_idx`/`_lemvec_V` — following CLAUDE.md hazard 4 (a config path is a
  host path: nothing here is read from a repo-relative path at inference time; the table's actual
  keys/vectors are copied into the component's own `to_disk` bytes).
- `scripts/seal_sa_arcfactored_bertvec.py` (new, not an edit of the release's own
  `seal_sa_arcfactored.py`): grafts a checkpoint into its `src` base and seals both `lemvec.npz` and
  `bertvec.npz` when the checkpoint's meta says to.
- `scripts/eval_sa_arcfactored_bertvec.py` (new): scores a grafted directory pipeline via
  `sud.CompoundCorpus.v1`, never plain `spacy evaluate --gold-preproc` — the arc-factored decoder's
  encoder reads MORPH (`Compound=Yes` is an INPUT feature for sa, `docs/sanskrit.md`), which a plain
  gold-preproc pass never supplies (no tokenizer runs). Confirmed the difference is real, not
  theoretical: MORPH F on a stock `spacy evaluate --gold-preproc` pass came back ~39; with
  `CompoundCorpus` supplying `Compound` as the reference does, ~49 on the same checkpoint/corpus.
  `ArcFactoredParser` defines no `.score`, so `dep_uas`/`dep_las` are computed by hand, identically
  to the existing `eval_sa_installed.py`'s recipe.

### What was changed in shared files (strictly additive)

`sud_joint_biaffine.py` and `train_arcfactored.py` are shared with the RELEASED sa arm's own
training recipe. Every change is gated behind a new, off-by-default flag/key
(`n_bertvec_dim=0`/`--bertvec` unset), so a checkpoint or invocation that never mentions `bertvec`
is byte-for-byte unaffected — verified by the fact that the grad-check's existing nine channels
still pass at their pre-existing tolerances after the edit (see above), and that `--src
training_sa_mp2_sub_s1/model-best` (the base every arm here still starts from, released and
untouched) was never written to.

## Training: three arms, one seed, epoch budget reduced from the release recipe

The release recipe (`CLAUDE.md`, sa 0.4.1 history) is `--joint --bilstm --joint-label --agreement
--direction --pos --lemvec --feat --presegment --batch 32 --dropout 0.2 --decay 0.95 --epochs 10
--seed 0`. This session trained the SAME recipe at **`--epochs 3`** — a resource-scoping decision
made explicit here, not hidden: three ~30-min-per-epoch, CPU-only (`NumpyOps`) training runs at full
epoch count would have cost several hours each, and this experiment's question is a CONTROLLED
comparison (does adding one channel move the number, in either direction, relative to a real vs.
shuffled control under IDENTICAL other conditions) rather than a release-quality convergence claim.
All three arms below share the exact same seed, batch, dropout, decay and epoch count; **only the
`--bertvec`/`--bertvec-shuffled` flags differ.** Absolute LAS numbers here should therefore NOT be
compared to the release's own fully-converged figures (which is why arm (a) exists — see next
section); the DIFFERENCES between (a)/(b)/(c) are the thing this experiment can actually speak to.

| arm | directory | flags beyond the shared recipe |
|---|---|---|
| (a) baseline | `training_sa_arcfactored_bertvec_baseline/` | none (reproduces the release recipe minus `--bertvec`) |
| (b) real bertvec | `training_sa_arcfactored_bertvec_real/` | `--bertvec` |
| (c) shuffled-control bertvec | `training_sa_arcfactored_bertvec_shuf/` | `--bertvec --bertvec-shuffled` |

## Evaluation

`scripts/eval_sa_arcfactored_bertvec.py <grafted-dir> <corpus>.spacy`, via
`seal_sa_arcfactored_bertvec.py` grafts onto each checkpoint's own `src`
(`training_sa_mp2_sub_s1/model-best`, matching the release). `CompoundCorpus`'s `gold_preproc=True`
splits each multi-sentence gold doc into one Example **per sentence** — which, usefully, matches
the `--presegment` regime every arm here was trained under (the decoder is "called once per Doc,
whatever it contains", `sud_arcfactored_parser.py`'s own docstring), so train and eval regimes are
matched without extra plumbing.

- **Vedic dev / test**: `corpus_sa_mwt_rl2/sa_vedic-sud-{dev,test}.relabeled_ext.csl_mwt.spacy`
  (the same corpus `LANGS["sa"]` already trains/tests on).
- **UFAL test**: `corpus_sa_ufal_holdout/sa_ufal_test.relabeled_ext.csl_mwt.spacy` — 60 sentences,
  494 tokens, **verified zero sent_id overlap with Vedic train** (this matters: the OTHER UFAL file
  that looks like "the test set", `sa_ufal-sud-test.relabeled_ext.csl_mwt.conllu` (230 sentences),
  is actually the FULL UFAL treebank BEFORE this project's own train/test split — 170 of its 230
  sentences are the exact sentences already folded into Vedic train, so scoring on it would both
  leak AND — since it still carries 125 unrelabelled `udep` gold tokens — score against a label set
  this decoder was never trained to predict. The 60/494 holdout is fully relabelled (0 `udep`) and
  leak-free, verified directly by sent_id set difference against `corpus_sa_mwt_rl2/train.csl_mwt.conllu`).
- **No UFAL dev exists.** UFAL is `train` (170 sent, folded into Vedic train) + `test` (60 sent,
  held out) only — there was never a three-way split, and this file does not invent one. Vedic dev
  is used for arm comparison; UFAL test is reported once per arm as the number this whole exercise
  is actually about.
- `spacy evaluate`'s stock gold-preproc path is NOT used (see architecture section above for why:
  it would silently delete the `Compound=Yes` MORPH input feature).

## Results

Full deployed pipeline (`tok2vec, tagger, morphologizer, lemmatizer, parser`), scored via
`sud.CompoundCorpus.v1` gold-preproc (see Evaluation above). One seed, 3 epochs each (best-epoch
checkpoint per arm — see "Training" above for exactly which epoch each arm's saved checkpoint is).
Bare-decoder (presegmented, no `clause_parser`/`sa_deva`) per-epoch numbers are in
`train_sa_bertvec_{baseline,real,shuf}.log`; the table below is the sealed full-pipeline number,
which is what actually matters (`docs/sanskrit.md`'s own convention: "the README reports Sanskrit on
UFAL... a training directory of the right name is not evidence").

| arm | Vedic dev LAS | Vedic test LAS | **UFAL test LAS** (n=494 — the number that matters) |
|---|---|---|---|
| (a) baseline (no bertvec) | 0.5535 | 0.5638 | **0.4575** |
| (b) real bertvec | 0.5637 (+0.0102 vs a) | 0.5676 (+0.0038 vs a) | **0.4372 (−0.0203 vs a)** |
| (c) shuffled-control bertvec | 0.5509 (−0.0026 vs a) | 0.5614 (−0.0024 vs a) | 0.4291 (−0.0284 vs a) |
| **(b) − (c): real vs. its own shuffled control** | **+0.0128** | **+0.0062** | **+0.0081** |

(`dep_uas`/`morph_acc`/`lemma_acc`/`tag_acc` per arm are in `/tmp/sa_bertvec_metrics/*.json` if
useful context; MORPH/TAG/LEMMA are IDENTICAL within a corpus across all three arms, as they must
be — `bertvec` reaches only the parser, so nothing upstream of it can move.)

**Two different comparisons say two different things, and both are real:**

1. **Real vs. its own shuffled control (the causally clean test)**: real bertvec beats the
   shuffled-control table on ALL THREE splits — Vedic dev +0.0128, Vedic test +0.0062, and, notably,
   **UFAL test +0.0081 too**. Same shape, same norms, same parameter count on both sides; the only
   difference is whether the type→row correspondence is real or scrambled. This is evidence the
   channel is not simply adding capacity/noise — the actual BERT-derived content of the table is
   doing something, consistently, even on the register it was never fit to help specifically.
2. **Real vs. no channel at all (the practical question)**: on Vedic, adding the real channel is a
   small win (+0.01 dev, +0.004 test) over not having it. **On UFAL — the register this whole
   exercise exists to move — adding the real channel makes the number WORSE, not better** (0.4575 →
   0.4372, −0.0203), though it is still better than adding the SHUFFLED version of the same channel
   would be (0.4291).

Read together: the channel carries genuine signal (comparison 1), but that signal is not the kind
of signal UFAL parsing needs, and folding it into the arc scorer at this scale costs more on UFAL
than it buys on Vedic. This is not a contradiction — a per-label linear bias learned mostly from
161,959 Vedic tokens (vs. 1,349 UFAL-train tokens already folded in) will fit Vedic's label
distribution first, and a channel that helps the arc scorer discriminate labels IN THE REGIME IT
WAS MOSTLY TRAINED ON can easily cost accuracy on a held-out register whose label/attachment
statistics differ, exactly the register-transfer risk `docs/sanskrit.md`'s own "UFAL vs Vedic"
framing exists to name.

**Standard caveats on top of the results themselves, not instead of them**: single seed, 3 of the
release recipe's 10 epochs (a resource-scoping choice stated above, not hidden), and a 494-token
UFAL test — `docs/sanskrit.md` already warns, about a differently-sized UFAL slice, that "the cost
is far better measured than the gain" at this token count. A handful of sentences moving between
correct and incorrect is entirely consistent with everything measured here; none of these numbers
should be read as more precise than they are.

## Go/no-go read

**No-go, as measured** — the practical question this exercise exists to answer (does this channel
help the epics register) comes back negative, not positive: real bertvec *hurts* the clean,
leak-free UFAL number relative to not having the channel at all (−0.0203 LAS), which is the
opposite of the premise this whole experiment was built to test. The one genuinely encouraging
finding — real beats its own shuffled control on UFAL too (+0.0081), so the channel is not inert —
is real but is not, on its own, a reason to ship or extend this: it says the CHANNEL MECHANISM works
as designed (a claim about the code), not that CONTEXTUAL SANSKRIT-BERT INFORMATION is worth adding
to this decoder at its current scale (a claim about the science), and the latter is what the task
brief actually asked.

Three things would need to change before this is worth a second, better-resourced attempt, not
because the mechanism is broken but because every one of them independently limits how much signal
this specific run could have found:
1. **A stronger base model.** `tanuj437/SanskritBERT` is 15M parameters, 6 layers, and — even after
   fixing the Devanagari-vocabulary bug — still tokenizes ~33% of real running text to `[UNK]`. Two
   of three candidates checked this session were unusable outright; a genuinely competent Sanskrit
   BERT (larger, IAST-native or with better subword coverage) may not exist publicly yet, and this
   session did not find one.
2. **More seeds.** Every number above is a single run; this project's own standing lesson (Rigor
   before trust, `NEGATIVE-RESULTS.md`'s meta-lessons) is that a single-seed gap this size is not
   yet distinguishable from noise, in EITHER direction.
3. **The full epoch budget.** 3 of 10 release-recipe epochs is enough to see the channel is not
   inert, not enough to see where it actually converges to.

None of that changes today's answer: for the epics-annotation project specifically, this channel is
**not** worth carrying forward on the evidence in hand. The honest version of this finding, not an
inflated one, is what `NEGATIVE-RESULTS.md`'s own standard asks for.

## Guardrail checks

- **No runtime torch/transformers dependency.** `sud_arcfactored_parser.py` (which reads
  `bertvec.npz` at inference) imports only `numpy`/`spacy` — confirmed by inspection, not merely
  asserted: the module has no `import torch`/`import transformers` anywhere, and `_bert_vecs()` is a
  plain dict lookup into an already-loaded `float32` array. `torch`/`transformers` are needed only
  by the one-time, offline `scripts/build_sa_bertvec.py` build step.
- **Hazard 4 (sealed weights, no repo-relative path at inference).** `to_disk`/`from_disk` copy the
  bertvec table's actual keys/vectors into the component's own directory (`bertvec.npz`), exactly
  like the existing `lemvec.npz` mechanism — never a path string. Verified by loading a grafted
  checkpoint from a COPY under `/tmp`, unrelated to this repo.
- **Incidental finding, not fixed here (out of scope for this task): the shared `tok2vec` base
  (`training_sa_mp2_sub_s1/model-best`, via `sud_analyser_embed.py`'s `sud.AnalyserFeatsEmbed.v1`)
  reads `vidyut-data/kosha` as a REPO-RELATIVE path, and fails to load from an unrelated CWD with
  "vidyut data not found at 'vidyut-data/kosha'"** — the exact hazard-4 defect class, but pre-
  existing and unrelated to this session's changes: the ALREADY-RELEASED `training_sa_arcfactored_
  leakfree_graft` checkpoint fails the identical way from `/tmp`, confirmed directly. Every
  evaluation in this document was run from the repo root (as every other sa eval script in this
  project already is — `eval_sa_installed.py`, `eval_sa_compound.py`, etc.), which is the correct,
  established usage pattern for an unpackaged research checkpoint; only a WHEEL needs to survive an
  arbitrary CWD, and this arm is not packaged. Worth a look if `training_sa_mp2_sub_s1` or its
  descendants are ever packaged directly (the currently-released sa wheel apparently avoids this
  some other way, since it does ship and load), but that investigation is outside this task's scope.
