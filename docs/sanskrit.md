# Sanskrit (`sa_sud_vedic_ufal_dcs`)

Extracted from `CLAUDE.md` so the main guide stays short — the same reason
`NEGATIVE-RESULTS.md` exists. Read this before touching the area it covers.

The most involved arm. It accepts **raw sandhied text** (IAST or Devanagari); CSL is an internal
representation no caller produces. Assembled by `scripts/add_sa_frontend.py`:

    tokenizer  sa.SanskritInputTokenizer.v3, carrying TWO trained models
                 stage 0  CSLise     raw text -> CSL   (`sa_presegment`, char tagger, 4.8 MB)
                 stage 1  de-CSLise  CSL -> tokens + Compound  (mechanical, exact)
                 stage 2  de-sandhi  MWT members -> unsandhied (`sud_unsandhi` transducer)
    sa_compound   FIRST      Compound for callers who pass TOKENS rather than text
    ... trained components ...
    clause_parser            per-sentence re-parse, punctuation morphology
    sa_deva       LAST       Devanagari FORM/LEMMA + Translit/LTranslit, iff input was Devanagari

Per-token output: `token._.unsandhied` (padapāṭha), `token._.translit`/`_.ltranslit`,
`token._.src_span` (character span in the RAW input). Wheel ~20 MB.

**Accuracy on classical/epic (the target domain):** CSLiser sentence-PM 80.17 IAST / 78.63
Devanagari; de-CSLizer exact; de-sandhifier 0.9885; morph 0.9259; pos 0.9597; lemma 0.9592. On Vedic
the same arms score morph 0.7787 / lemma 0.8719 — the deliberate cost of DCS being 90 % of the
morphology training data.

**Representation: DCS multiword tokens** (`restructure_sa_csl.py`, `rebuild_sa_csl_mwt.sh`). An MWT
is an **orthographic word**, per DCS's own readme, not a compound. Measured directly on DCS: fusion
covers bound junctions (compound / preverb / privative) and **vowel coalescence** only — NOT
avagraha (`ko 'nasūyakaḥ` keeps its space), NOT consonant-final + vowel-initial. Every token INSIDE
an MWT is unsandhied (0/219 internal and 0/182 final carry sandhi) because the range line holds the
sandhied surface; a token that IS its own orthographic word keeps its sandhied surface (36.2 %
differ). `# text` stays the **CSL** line (the tokeniser reads it — CSL carries the syntactic word
boundaries that let it split without solving segmentation first); the orthographic rendering is
emitted as `# text_ortho`. NB DCS is romanised IAST; the Devanagari treebanks differ (UFAL writes
`वह्निरिद्रः` solid because the script cannot render a bare consonant before a vowel).

**Cost, accepted by user decision:** against the previous pausa-normalised representation, tag_acc
−1.14 / UAS −1.13 / **LAS −1.68** (0.5601 → 0.5433), because standalone tokens no longer collapse
their sandhi variants — vocabulary 32 318 → 38 123 types, hapax 58.3 → 61.3 %. Bought: DCS
consistency, gold `Unsandhied` kept as annotation, a 100 %-exact tokeniser contract on 77 % of
tokens. As always here, the test FORMs themselves differ between arms, so comparisons across
representations are not strictly like-for-like — the trees are identical, only the surface changes.

**Sandhi machinery.**
- `external_sandhi.py` — forward classical external-sandhi engine (`join_pair`): vowel coalescence
  (savarṇa/guṇa incl. `a+ṛ` → word2 `r`, vṛddhi, yaṇ, ayādi **glide-preserving** — `e/o+V → ay/av`,
  NOT bare hiatus, so the junction stays reversible), visarga, `m→ṃ`, `-t→-d/-c/-j`, `-n→-ṃs/ñ/nn`,
  `t+ś→cch`, stop voicing; `internal=True` suppresses external-only rules. **No gold sandhied text
  exists**, so this is rule-based generation validated by round-trip + textbook unit tests.
  ⚠ The glide-preserving ayādi is load-bearing: with bare-hiatus ayādi, the `-a/-ā` hiatus would be
  ~33 % ayādi and the visarga-reversal rule wrong.
- `apply_vedic_sandhi.py` — applies it within each Vedic sentence. `generate()` chains junctions
  **sequentially left-to-right**; computing them independently mishandles single-character words,
  notably the emphatic particle `u` (`atha u āhuḥ` → `ath' u āhuḥ` wrong vs `ath' ô āhuḥ` right).
- `sa_csl_prep.py` (UFAL) — alignment-based CSL: Devanagari→IAST, re-segment MWTs, hard cases
  hand-corrected via `sa_ufal_csl_overrides.tsv`; typographic double quotes → guillemets `«»`.
- `desandhi_csl` (in `sa_tokenizer.py`) + `revert_csl_sandhi.py` — the reversal, in six stages:
  (0) dropped visarga, ayādi glide, yaṇ, and bare-glide `v`/`y` → the underlying vowel; (0.5) guṇa of
  a following vocalic ṛ/ḷ (word2's `r`/`l` before a consonant → `ṛ`/`ḷ` — unambiguous because no
  native word begins `r`/`l` + consonant); (1) the notation-marked coalescence and avagraha;
  (1.5) context-sensitive sibilant/palatal junctions, gated by a **gold-derived lexicon** of genuine
  consonant-final / ch-initial stems (`_SIB_FINAL` 17 / `_C_FINAL` 19 / `_J_FINAL` 22 / `_L_FINAL` 1
  / `_CH_INITIAL` 90); (2) deterministic final-consonant reductions (`-s`/`-r` → `-ḥ`, voiced stop →
  voiceless, `-ṃ` → `-m` before a non-sibilant consonant, `-nn` → `-n`); (3) the **law of finals**
  (`_LAW_OF_FINALS`, 57 entries, Whitney §141-2 + gold) normalising genuine consonant-final stems to
  their pausa form (`vāc`→`vāk`, `diś`→`dik` but `viś`→`viṭ`), applied to compound members too so a
  stem has one form regardless of position; (4) daṇḍa normalisation (any double daṇḍa → `‖`).
  Stage 0 must run before stage 1 (a coalescence-derived hiatus must not be read as a dropped
  visarga) and before stage 0.5 (which needs word2 still consonant-initial).
  **Punctuation:** non-coalescent sandhi applies straight ACROSS a sentence-medial mark (a comma, or
  a single daṇḍa when the sentence closes with a double one — a metrical, not phonological, break);
  a pause (`. ? !`, a double daṇḍa, a lone single daṇḍa) blocks every rule, since the flanking words
  already stand in pausa. The medial test is **document-dependent**, exactly as in `clause_parser`'s
  `sent_scheme="danda"`. Coalescent reversions stay adjacency-only (no mark can sit inside a fused
  syllable). Verified by inserting a mark at all 147 368 non-coalescent junctions: 0/206 440 reverted
  forms change.
  **Not reverted** (genuinely ambiguous even with the lexicon): `-j`/`-h` finals and word-final
  `-c`/`-ś`/`-ṣ` at pause, and `-ā`/`-a` before a voiced consonant. Known accepted collision: the
  ~0.8 % `-u`-stem vocative in `-o` (95 train tokens — `go`→`gaḥ`, `viṣṇo`→`viṣṇaḥ`); an `_O_FINAL`
  guard would fix it but would drift the corpus, so it is a candidate for the next rebuild.

**Tokeniser contract.** `sa_tokenizer.py` is the only tokeniser in the project that *rewrites* what
it reads, so `doc.text` is NOT the input and a token form is generally not a substring of it. Every
token therefore carries `token._.src_span`, the half-open span of the RAW input it came from
(extensions registered at `--code` import, `has_extension`-guarded since loading two models in one
process imports it twice). Mechanism: normalisation is not length-preserving, but **every boundary
this tokeniser can produce falls on a character that `normalise` maps 1:1** (whitespace, `_PUNCT`,
`-`), so the input is segmented at those anchors, normalised per segment and aligned; the piecewise
result is **checked** against `normalise(text)` and all spans drop to None if they disagree — an
exotic input can cost the offsets but can never change the tokens. In practice the spans **tile the
input exactly** (209 455/209 455 corpus tokens spanned); the only unspanned characters are the
inter-token spaces, and a compound member owns its join hyphen.

**`Compound=Yes` as an INPUT feature (+1.30 LAS).** sa is the first arm to READ morphology, and
every component's embed lists `MORPH`. Stripping the compound-join marker to leave clean wordforms
cost ~0.5 LAS because the marker had been *visible* inside the token form; this puts the cue back as
a feature. Deriving it needs `_NON_COMPOUND_JOIN` (23 types): the CSL hyphen joins samāsa members
(`Compound=Yes`), verb preverbs and the privative `a-/an-`, and excluding the closed
upasarga+privative list lifts the bare marker's P 0.775 / R 0.713 to **P 0.9998 / R 0.9997**.
Three pieces are needed and omitting any one breaks it silently: `sud.CompoundCorpus.v1` (under
`gold_preproc` the tokeniser never runs, so the feature would be absent in training and present at
inference — it copies **only** `Compound`, which is not leakage precisely because the tokeniser
supplies the identical value at runtime); `clause_parser` re-imposing the tokeniser's verdict (the
morphologizer overwrites `token.morph`); and explicit `MultiHashEmbed` + `MaxoutWindowEncoder` in
place of `HashEmbedCNN`, which hard-codes NORM/PREFIX/SUFFIX/SHAPE. Result: LAS +1.30, UAS +1.64,
`Compound` F 0.889→0.999, propagating to Mood/Tense/Person/Case.
**`sa_compound`** (first in the pipeline) re-derives the feat from token adjacency for callers who
pass pre-tokenised input — exact on real text (19 584/19 584, precision 1.0000). Token-input LAS:
0.5169 (no feat) / 0.5478 (fallback) / 0.5601 (full feat). Evaluate with
`scripts/eval_sa_compound.py`, not `spacy evaluate`, and do **not** add `sa_compound` to an eval
pipeline that already gets the feat from the reference (it overwrites 1 019 gold values with its own
737).

**Compound membership the annotator left implicit (`sa_compound_rule.py`).** A samāsa member is in
STEM form — the final member carries the compound's case, number and gender and every member before
it is morphologically bare — so inside a multiword token, a non-final member of a nominal-capable
word class (NOUN/PROPN/DET/NUM/ADJ/PRON, **or a participle**) carrying **no morphological features
proper** is a compound member whether or not the treebank says so. Six tokens across UFAL and DCS:
`dharma` in `dharmopārjitabhūrivibhavo`; `svasti-daḥ`, `bhāga-karaḥ` and `sarva-dehinām` in one DCS
nāmāvalī whose FEATS were never filled in; and the two participles `vṛkta-barhiṣam` (the Rigvedic
bahuvrīhi) and `svayaṃvara-āgatā-tyāgāt`. `dharma` is the one that proves the rule rather than
assuming it — the treebank DID record its membership, in the **XPOS** column, one field left of
where it belongs; `normalise_sa_xpos.py` cleaned that cell and deliberately left FEATS alone, so the
only record of it was deleted and the compound has been a member short ever since, rendered
`dharm' ôpārjita-…` (a separate coalesced word) instead of hyphen-joined. The two scripts now
compose: the rule puts the fact in FEATS, `normalise_sa_xpos.py` clears the stale XPOS copy.

Three things about it are load-bearing. **`VerbForm` is a POS SUBTYPE, not a morphological feature.**
It says which kind of word this is — participle, converb, finite verb — not how the word is
inflected, so a participle whose only FEATS is `VerbForm=Part` is morphologically bare and the rule
admits it; it is also the only thing identifying a participle at all, since UFAL and DCS both write
one as `VERB` + `VerbForm=Part` rather than giving it a UPOS. Counting it as morphology silently
costs both participles above — and `add_compound` has to KEEP it when it stamps, or the membership
is recorded by throwing the participle away.
**"No morphological features" is not the same test as "is a bare stem"** where morphology is
unannotated, so the rule also requires the multiword token's FINAL member to be able to END a
compound — a nominal or a participle, never a conjunction, a particle or a finite verb. That is the
same premise read from the other end, and it is what the numbers turn on: without it the rule fires
on 11 tokens of which only 6 are right, the other 5 being four `X-aḥ + ca` sandhi joins
(visarga-final nominatives with empty FEATS) and UFAL's `dūra` in `dūrādevāśṛṇot`, where the
orthographic word is `dūrāt eva aśṛṇot`. With it: 6 fired, 6 right.
**And it belongs on the SOURCE treebanks' own multiword tokens, never on the orthographic groups
`restructure_sa_csl.py` builds** — those group anything external sandhi fused, and a fused group can
perfectly well end in a nominal, so the guard does not save it: run downstream it stamps `kiṃca`
45 times over, in `kiṃc' âtr' ânnam` and friends.

**Per-component affix windows (`sud.MultiHashEmbedAffix.v1`, `sud_affix_embed.py`).** `MultiHashEmbed`
plus one hash-embedded table per configured affix length, computed from the token string in the
forward pass — **exactly equivalent to the stock layer when no affix is configured** (verified
byte-for-byte by `check_affix_embed.py`), so switching an arm stays single-variable. Safe on the
*dedicated* encoders because the freeze recipe means only the new component sees it (all frozen
components verified byte-identical). Lexeme-level `SUFFIX` stays at spaCy's 3.
`make_sa_morph_arms.py` generates the arms (asserting each differs from the baseline **only** inside
`morphologizer.model.tok2vec`) and `train_sa_morph_arms.sh` runs and scores them.
**Adopt suffix 5 / 8 000 rows (+2.0 MB):** morphologiser +1.19 mean over three seeds (baseline
0.8050/0.8075/0.8087 vs 0.8208/0.8169/0.8191 — **no overlap**), lemmatiser +1.60. The features that
move are the ones an information-theoretic probe predicted in advance — Voice +17.4, VerbForm +6.6
(passive `-yate`, participial `-mānaḥ`, future `-ṣyati`, all outside a 3-character window) — and a
`w96` capacity control that widens the encoder *without* the feature buys only +0.44 with Voice
+2.9, so **the gain is the feature, not the parameters**. On the DCS representation it replicates:
morph_acc +1.33, pos_acc +1.34, lemma_acc +1.43. Do NOT put it on the base `tok2vec`
(see NEGATIVE-RESULTS).

**`sud_unsandhi`: a LEARNED sandhi reversal (0.9788 vs the rule's 0.9446).** Under DCS a standalone
token keeps its sandhied surface, so the padapāṭha form is no longer derivable from FORM — but the
treebank records it on 100 % of Vedic tokens, so it can be learned. It must be: the treebank wants
`saṃ`→`sam`, `udag`→`udak`, `nir`→`niḥ` but `prāc`→`prāc`, `catur`→`catur`, `tad`→`tad`. Identical
surface shapes, opposite answers — the choice is lexical. Implementation: spaCy's edit-tree
lemmatiser under the freeze recipe, trained through a corpus where LEMMA has been replaced by the
`Unsandhied` value (`make_unsandhi_corpus.py`), then re-homed into `SudUnsandhi`
(`add_sud_unsandhi.py`) which writes `Token._.unsandhied` instead of `token.lemma_`, so both
edit-tree components coexist. 28.9 % of training tokens need a genuine edit, so this is not a
majority-class win. **Known limit:** it predicts from the FORM the tokeniser produced, so it cannot
repair a token already de-sandhied wrongly (the ~4 % MWT-internal residue); standalone tokens, 77 %
of the total, are exact by construction, so the compounding is bounded.

**The daṇḍa IS the MISC separator, so its own gold cannot be read with `split("|")`
(`scripts/conllu_misc.py`).** `Unsandhied` lives in MISC, CoNLL-U separates MISC attributes with
`|`, and the Sanskrit daṇḍa is that same character — so a daṇḍa token's padapāṭha form is written
`Unsandhied=|`, and every naive reader in the sa chain returned the EMPTY STRING for it. Because
`Unsandhied` sorts last, the pipe that swallowed the value was the one immediately before the
newline. The failure was not symmetric with a missing value: `make_unsandhi_corpus.py` parks the
value in the LEMMA column, so an empty read wrote an **empty column 3** — a malformed row, not an
absent lemma — and scored the daṇḍa as a token "needing an edit", i.e. supervision to DELETE it.
`sa_csl_prep.set_misc` was worse in the other direction: it dropped the empty item on rewrite, so a
pass that only meant to set `SpaceAfter` turned `Unsandhied=|` into `Unsandhied=` permanently. An
empty MISC item is not legal UD, so it can only have come from a literal `|` ending the previous
value; `conllu_misc` folds it back and every sa reader and rewriter now goes through it. Verified
byte-identical on every sa/UFAL/DCS corpus in the repo — none of which carries a daṇḍa
`Unsandhied` today, which is exactly why nothing complained.

**The CSLiser (`sa_presegment.py`, `train_samhita.py`).** A character tagger turning continuous or
spaced sandhied text into CSL. Gold data is synthesised, not annotated: CSL and the true sandhied
surface differ at exactly ONE junction class — vowel coalescence, which CSL splits to stay
reversible. `external_sandhi.COALESCE_SURFACE` is that one difference, **derived by iterating
`_coalesce`** so it cannot drift from the engine. `make_samhita_pairs.py` writes the triples with
zero round-trip failures. Labels are character-INDEPENDENT (59 of them), so the model learns "insert
a break here", not one class per character; the word-vs-compound distinction comes free from
`apply_vedic_sandhi`'s `bound[]` (Hellwig & Nehrdich 2018 conflate the two; we cannot, because the
compound divider is what makes `Compound=Yes`). The task is **local** — a pure count model over
character windows (`baseline_samhita.py`) plateaus at ±3 (36.07 F unigram → 67.67 at ±1 → 83.84 at
±2 → **86.00 at ±3** → 86.10 at ±5), so a small CNN suffices and 86 F is the floor.
Model: `Embed → depth × residual(expand_window + Maxout) → Softmax`, pure Thinc. Early-stop on dev
**split-location F**, not character accuracy (84 % of characters are "keep").
`models/sa_presegment_dcs`, trained on 20 164 Vedic + 172 966 DCS sentences: **97.91 split-loc F /
74.87 PM on DCS (the target domain)**, 93.98 / 53.75 on Vedic, 92.55 / 40.47 on unseen
Suśrutasaṃhitā — the honest number for arbitrary input. For scale: rcNN-SS 96.84 F / 87.08 PM,
TransLIST 98.86 / 93.97 on their own benchmarks, with far more data; **do not read these as
like-for-like**. Weakest frequent class is the compound break `=-` (F 60.2, recall 52.9) — precisely
what feeds `Compound=Yes`.

⚠ **`_cslise` fed the ortho CSLiser an input regime it was not trained on** (fixed 2026-08-04, worth
4.83 split-location F). `to_csl`/`_cslise` split the normalised text on spaces and predicted chunk by
chunk — CORRECT for the original CSLiser, trained on continuous saṃhitā with no space in its
vocabulary, and wrong for the released `sa_presegment_ortho`, 381 775 of whose 386 260 training rows
contain a space. Whole spaced string (as trained) 0.8731 split-loc / 0.7882 PM vs space-split chunks
(as deployed) 0.8248 / 0.7269, so the released model had been doing worse than its own published
numbers. **The fix asks the model instead of assuming**: `Presegmenter.reads_spaces` is True iff `' '`
is in the character inventory `build_vocabs` filled from the training rows. Same shape as the
unset-vs-empty MORPH bug — an invariant true of an earlier model, silently false for its replacement,
with nothing raising. Chunking stays for a continuous-saṃhitā CSLiser, where it is required.

**End-to-end budget.** `scripts/eval_sa_raw.py` scores span-matched — spaCy's `Example` aligner
CANNOT be used, because a wrong coalescence label emits different CHARACTERS, not just a different
split, so the two texts diverge.

| input | token F | LAS |
|---|---|---|
| gold tokens (gold-preproc floor) | — | 0.5457 |
| gold CSL (oracle) | 1.0000 | 0.5420 |
| raw saṃhitā, CSLiser output | 0.8699 | **0.4382** |

So the tokeniser + transducer together cost **0.4 LAS** and the CSLiser costs **10.4** — any further
effort belongs there. NB the oracle only reaches parity thanks to the unset-vs-empty MORPH fix;
before it, perfect tokenisation still lost 6.81 LAS.

**DCS trains the morphologiser and lemmatiser, NOT the parser** — worth stating plainly because
the joint arm makes it look otherwise. `make_sa_multitask_corpus.py` builds the DCS docs with no
heads or deps at all (the only representation spaCy reads as genuinely missing), so the parser takes
no gradient from them: 244 481 sentences / 1 732 852 tokens feed tag/morph/lemma, and the parser sees
only the 21 647 sentences / 163 308 tokens of Vedic + UFAL that carry syntax. The tagger is in the
first group but is predicting the morphologiser's labels — sa's XPOS is a copy of UPOS on 100 % of
tokens in both halves. So quote the DCS size against `pos_acc`/`morph_acc`/`lemma_acc` and the
syntax size against UAS/LAS; a dataset figure for this arm is meaningless without saying which.

**BUILD PROVENANCE — read this before rebuilding anything.** sa has more derived corpora than any
other arm (35 `corpus_sa_*` directories) and several look interchangeable and are not. What actually
feeds what:

| corpus | built by | feeds |
|---|---|---|
| `corpus_sa_csl_mwt` | `rebuild_sa_csl_mwt.sh` → `restructure_sa_csl.py` **`--forms dcs`** | the base/dev arms |
| `corpus_sa_unsandhi` | `restructure_sa_csl.py` **`--forms csl`** → `*.cslforms.conllu` → `make_unsandhi_corpus.py` | `sud_unsandhi` |
| `corpus_sa_mwt_rl2_norm_new` | the rl2 subtype relabel + `make_norm_corpus.py` | **the RELEASED parser** |

The **two `--forms` modes are the trap**. `dcs` writes an MWT-internal member unsandhied and strips
the CSL marks; `csl` keeps the verbatim de-CSLized piece, marks and sandhi included. So the same
sentence is `kṛśānām` in one and `kṛśānāṃ` in the other, `upadadhīta` versus `ôpadadhīta`. Rebuilding
`corpus_sa_unsandhi` from the `csl_mwt` files looks right, runs clean, and silently produces a corpus
31 107 lines different from the one the released transducer was trained on. The tell is the CSL
notation in the FORM column; the check is that the `.spacy` files are authoritative and can be
compared against directly (`DocBin.get_docs` → token texts), which is how this was settled.

**Two stages are hand-run and recorded nowhere**, so budget for reverse-engineering: the `_new`
regeneration of `corpus_sa_mwt_rl2_new` (19 Aug, the UFAL-leak-fixed split — Vedic train 161 959 +
UFAL **train half** 1 349 = 163 308 tokens, UFAL test held out), and the construction of
`data_samhita/train_ortho.jsonl`. The CSLiser's *invocation* IS recorded, in
`train_samhita_ortho.log`: 386 260 train rows, `dev_ortho.jsonl` 6 000, width 128 depth 8, best at
epoch 10. Its *training set* is not.

The released parser is `training_sa_mp2_sub_s1/model-best` (`SA_BASE` in `package_sud.sh`), from
`configs/config_sa_morphparse2.cfg` at **seed 1** of the three-seed sweep in `queue_sa_subtype.sh`.
That config **freezes tok2vec/tagger/morphologizer/lemmatizer** and sources them from
`training_sa_mt2_analyser_s1/model-best`, so a corpus change reaches only the parser unless those
are retrained too.

**The released arm is JOINT MULTI-TASK**, breaking the freeze recipe every other arm uses:

    metric      3 encoders   1 encoder      metric      3 encoders   1 encoder
    tag_acc       0.8850      0.8908        dep_uas       0.6805      0.6514
    pos_acc       0.8866      0.8933        dep_las       0.5439      0.5140
    morph_acc     0.7787      0.7836        UFAL LAS      0.3873      0.4163
    lemma_acc     0.8719      0.8745        wheel size    25.85 MB    19.16 MB

Everything improves except parsing, and on held-out UFAL (classical prose, the actual use case) LAS
rises while Vedic falls. Accepted by user decision because the target is classical. NB the UFAL
figure rests on **416 tokens** and Vedic on 18 161, so the cost is far better measured than the gain,
and `spacy convert -n 10` makes a 60-sentence holdout only 6 resampling units.

**The README reports Sanskrit on UFAL, not Vedic**, since the arm was chosen for classical prose:
1843-token `corpus_sa_ufal_eval` test, gold-preproc, **UAS 52.2 / LAS 37.3 / `comp:obl` F 27.6 /
TAG 72.1 / POS 75.2**. This does NOT reproduce the 0.4163 above (a 494-token arm-selection holdout,
where the shipped arm scores 31.97). Three UFAL test sets give 32.0 / 37.3 / 41.6 — a ~10-point
spread driven by which few hundred tokens you pick, so treat any single classical figure as
approximate and prefer the largest test when publishing.

**Also noted, not done:** DCS (CC BY 4.0) carries REAL editorial sandhied text aligned with per-token
`Unsandhied=`, and the join is already present (`# sent_id = 70280_1` is a DCS sentence id + clause
index; MISC carries DCS's `LemmaId`/`OccId`). That is the only way to check whether
`external_sandhi.py`'s rule-based generation matches real sandhi, which the whole representation —
released model included — currently rests on unverified.


**Clause merging, and the first sa arm with punctuation** (`merge_sa_reparse.py`,
`build_sa_pmerged.sh`, `configs/config_sa_mp2_pmerged.cfg`). The treebank splits its sentences into
CLAUSE units — `sent_id` `…_1`, `…_2`, `…_3` off one base — and gives each its own root. Regrouping
them by base id is trivial; the question is what relation joins them, and the answer is *ask the
parser*: merge the units into one token sequence, re-parse the merged string, and if the re-parse
attaches unit *n*'s root into an EARLIER unit, take that arc, head and label together. Otherwise the
unit keeps its own root. On the training split that links 2 677 of 4 366 non-initial units and leaves
1 689 alone, choosing `conj:coord` 1 065 times, `parataxis` 852, `comp:obj` 221, `subj` 110, `mod`
103, `comp:obl` 87 — and the corpus comes out single-rooted 92.1 % of the time (train; dev 91.3,
test 89.9) rather than one root per clause. A constant-`parataxis` merge (`merge_sa_clauses.py`) came
first and is kept only as the thing this replaced: it asserts a relation the treebank never claimed.

The treebank realises no punctuation at all — 0 PUNCT tokens, 0 `punct` arcs — but RECORDS it, as
`Punctuation=fullStop` / `Punctuation=comma` in MISC on the token each mark follows. `--punct` turns
those records into tokens. Three things had to be got right, each of which failed first:

- **Which mark.** The mapping is EDITORIAL, matching what DCS is encoding: `fullStop` → double
  daṇḍa (verse end), `comma` → single daṇḍa (half-verse). A *syntactic* mapping was written first —
  demote a fullStop internal to a merged sentence to a single daṇḍa — and discarded, because then a
  double daṇḍa would never once appear mid-sentence in training while a user pastes verses whose
  marks fall where the metre puts them. That is standing hazard 10 arriving through the training
  data. Being faithful costs two harmless oddities: 28 dev sentences end in a single daṇḍa (their
  last recorded mark is a comma) and 229 end with no mark.
- **Which STRING.** Not `।`/`॥`. The sa tokeniser transliterates to CSL and folds every double
  daṇḍa to `‖` (U+2016), so Devanagari `।॥`, ASCII `|` `||` and CSL all arrive at the parser as
  `|` / `‖` — those two strings are the only ones it can ever be shown, so those are what the corpus
  carries.
- **Where it goes.** A mark recorded on a token INSIDE an MWT is emitted after the LAST member of
  that MWT: it follows the whole surface word, and an `n-m` range row may not span a token that is
  not one of its members. Emitting it in place put 45 marks inside a range.

One more trap on the way out: `make_norm_corpus.py` ran the sandhi transducer over the marks and
appended a visarga to 93 of them (`‖` → `‖ḥ`) — it had never met a punctuation token. It now skips
any token with no letter in it. `t.is_punct` is NOT the test: Unicode files the single daṇḍa `|`
under Sm, so it comes back False.

`config_sa_mp2_pmerged.cfg` trains the morph-first arm on this corpus through
`sud.GoldTokNormCorpus.v1` — whole multi-sentence documents with gold tokenisation, so the parser
learns where a sentence STARTS — and must therefore be evaluated WITHOUT `--gold-preproc`, which
would hand it the boundaries for free. If it works it removes `clause_parser`'s reason to exist for
sa: that component splits on daṇḍas and strips them precisely because the parser had never seen one.

## Which parser: transition or arc-factored (2026-12-20)

**Arc-factored, retrained, with the morphology-pair scorer.** Not the arc-factored arm that 0.4.x ships.
Vedic test, three seeds each, epoch and scorer weight chosen on dev, identical upstream components:

| | gold tokens UAS / LAS | gold CSL LAS | raw text LAS | UFAL LAS (494 tokens) |
|---|---|---|---|---|
| released 0.4.2 (one seed, old labels) | 69.19 / 55.86 | 56.31 | 51.73 | 46.76 |
| transition (`mp2_sub_s0-2`) | 70.65 / 57.46 | 57.74 | 53.28 | 46.63 |
| arc-factored, right inputs and labels | 70.77 / 58.37 | | | |
| **+ morphology-pair scorer** | **71.93 / 59.31** | **59.43** | **54.68** | **51.21** |

Raw is `eval_sa_raw.py` on `test_iast_spaced.jsonl` (2 545 sentences) through the whole pipeline; UFAL is also whole-pipeline.
The decoder alone is worth +0.9 LAS and its UAS is level; it is clearly better on crossing arcs (+7.4 LAS, seed 0) and
sentence roots (+4.8) and slightly worse on ordinary short projective arcs. The scorer is what makes every seed beat
every transition seed. Costs: 46 MB against 36 MB on disk, 5.2 against 3.3 ms per sentence. MISC rules, mean of
three seeds (arc / transition / 0.4.2): Reported F 67.1 / 70.5 / 60.6, Idiom 62.3 / 63.5 / 60.7, InIdiom 67.3 / 68.9 / 65.5
— the transition arm is slightly ahead there.

**What was wrong before.** (1) `make_plain` built docs from bare words, so the parser trained on tags 8-13 points
below what the tokeniser's NORM and `Compound` give. (2) `LANGS["sa"]` named `corpus_sa_mwt_rl2`, which predates the
subtype restoration. (3) The transition baseline was scored on bare words too: 44.55 where it does 57.80. (4) `clause_parser`
re-parsed without the lemmatiser, which the lemma-vector bias reads. (5) `sa_compound` overrode the reader on
gold-token docs, so every recorded full-pipeline figure was low; the readers now set `compound_flags`.
(6) A long call was scored as one dense matrix: 12 000 characters took 7.5 GB and about a minute. Decoding now runs in spans of
at most 300 tokens (1.55 GB, 3.3 s); output on the test set is byte-identical.

**The morphology-pair scorer** (`sud_morph_pair.py`, `train_morph_pair.py`): a small MLP over the FEATS of the
dependent, the FEATS of the head, their agreement, distance and the finite verbs between them, added to the biaffine scores.
+0.94 LAS mean (+1.11 / +0.83 / +0.87); a control that sees only UPOS and distance gets +0.28. Rebuild:

    python scripts/train_arcfactored.py --lang sa --joint --bilstm --presegment --joint-label --agreement \
        --direction --pos --lemvec --feat --batch 32 --dropout 0.2 --decay 0.95 --epochs 10 --dev-select \
        --seed 0 --save training_sa_arcfactored_norm_s0
    python scripts/train_morph_pair.py fit  --lang sa --like training_sa_arcfactored_norm_s0 --out models/sa_morph_pair/s0.npz
    python scripts/train_morph_pair.py tune --lang sa --ckpt training_sa_arcfactored_norm_s0 \
        --scorer models/sa_morph_pair/s0.npz --out models/sa_morph_pair/s0_tuned.npz
    python scripts/seal_sa_arcfactored.py --checkpoint training_sa_arcfactored_norm_s0 \
        --morph-pair models/sa_morph_pair/s0_tuned.npz --out training_sa_arcfactored_morphpair_s0_graft

**The next lead is the tagger.** The correct reading is in the top five of the morphologiser far more often than it is first,
and gold FEATS are worth about 3 LAS even to a parser that never trained on them. Choosing reading and tree jointly has since been tried: see "Parsers trained on these labels" below, which also
repeats this comparison on the corrected labels.

## Where `mod` and `comp:obl` come from (2026-12-20)

The Vedic treebank leaves 16 189 tokens as `udep`. The corpus every parser through 0.5.0 trained and scored on
(`corpus_sa_mwt_rl2_norm_new`) has none, and does not say who decided:

| decided by | tokens (train + dev + test) |
|---|---|
| rules on the annotators' own subtype (`@instr`, `@goal`, …) | 9 843 |
| rules on verb and case | 1 516 |
| qwen3:8b | 3 718 |
| a (subtype × Case) table fitted mostly on the qwen decisions | 1 112, plus all 125 in UFAL |

**Two rules were wrong.**

- **Passive agents counted as selected obliques.** `derive_sa_comp_frames` accepted `comp:obl@agent` as evidence that
  a verb selects a case, so a bare instrumental under kṛ, dā, āp, vac or abhipad became `comp:obl` (*anayā vīryaṃ
  karoti*), while `udep@instr` under the same verbs became `mod`. All 8 Ins, 3 Gen and 1 case-less frames rested on agents.
- **Every bare locative became `mod`**, including those under dhā and hu, whose `@goal` locatives become `comp:obl`. On
  held-out subtyped tokens "Loc → `mod`" is right 74.4 % of the time. It is right 90.3 % once the verbs with a `@goal`
  or `@path` locative in train are left out, and those now stay `udep`. "Abl → `mod`" is right 98.7 % and stands.

**The first bug reached the LLM.** Its few-shot examples are drawn from `gold/gold_sa.jsonl`, where every instrumental is
`complement` for the same reason. It then called 67 % of bare instrumentals `comp:obl`, where 96 % of the
subtyped ones fall in classes we call `mod`. That file still has the bug, so do not benchmark Sanskrit on it.

**The fix.** `corpus_sa_mwt_rl3_norm` keeps the rules that survive, with the verb rules below (10 888 tokens), and returns the other 5 301
Vedic tokens and all UFAL ones to `udep`:

    python scripts/relabel_ext.py --lang sa --no-model --keep-subtype --out-suffix .relabeled_rules.conllu
    python scripts/build_sa_udep_corpus.py

LAS against it is not comparable with any earlier Sanskrit figure.

### Parsers trained on these labels, and the joint model (2026-12-20)

Vedic test, GOLD TOKENS, predicted morphology, mean of three parser seeds (the joint rows also average three joint-model seeds):

| | UAS | LAS | range of LAS | dev LAS |
|---|---|---|---|---|
| transition | 70.20 | 57.06 | 56.89-57.18 | 57.44 |
| arc-factored | 71.29 | 58.52 | 58.15-58.81 | 59.00 |
| arc-factored + morphology-pair scorer | 72.21 | 59.26 | 58.94-59.58 | 60.35 |
| **joint reading + tree** | 72.68 | **59.83** | 59.49-60.07 | **60.69** |
| arc-factored, jackknifed tags | 71.43 | 58.72 | 58.67-58.75 | 58.21 |
| + scorer | 72.57 | 59.68 | 59.58-59.80 | 59.64 |
| joint reading + tree | 72.96 | 60.29 | 60.11-60.54 | 60.09 |

**The joint model** gives each token a variable over the six most probable tagger readings and one over (head, label), runs three rounds of
loopy belief propagation, and decodes the tree from the marginals. Every seed beats the same parser with the scorer alone. It is worth
+0.57 LAS, and lifts the share of tokens with the correct reading from 79.73 to 82.4. An oracle that picks the correct reading
whenever it is in the top five reaches 62.92, so the model recovers about a sixth of that gap.

**Training the PARSER on jackknifed tags is unresolved**: with the joint model on top it gains 0.46 on test and loses 0.60 on dev. Dev is what
selects, so 59.83 is the figure to quote, not 60.29. (The joint model itself is always fitted on jackknifed readings.)

**With verb evidence, on all three conditions** (2026-12-20, three parser seeds, one joint fit, test scored once after every choice was
made on dev; raw and UFAL go through the tokeniser and `clause_parser`):

| | gold tokens UAS / LAS | readings correct | `comp:obl` F | raw text LAS | UFAL LAS (494 tokens) |
|---|---|---|---|---|---|
| transition | 70.20 / 57.06 | 79.73 | | 52.75 | 45.01 |
| arc-factored + scorer | 72.21 / 59.26 | 79.73 | 38.7 | 54.58 | 48.99 |
| joint | 72.67 / 59.82 | 82.40 | 37.8 | 55.06 | 49.19 |
| **joint + verb evidence** | **72.68 / 60.23** | **82.38** | **43.1** | **55.39** | 49.19 |

**Verb evidence** (`LabelEvidence` in `sud_joint_reading.py`): training-set counts of label by (head lemma, dependent class and case), shrunk
towards the counts for that class and case, added to the arc scores as a log ratio at weight 0.5. Nothing is refitted. Dev 60.68 -> 61.14, up for
all three parsers. NOMINAL dependents only: counting clauses, particles and auxiliaries as well gives 61.19 but takes parataxis F from 25.4 to
20.9 and comp:aux from 55.9 to 37.1, since *iti* then goes to `comp:obj` under any verb of saying.

**Runtime.** `scripts/sud_joint_reading.py`, numpy; identical to the torch model on all 23 862 dev tokens for three parser seeds. 3.9 ms per
gold-token sentence against 2.2 with the scorer, on an idle machine. One 12 000-character call takes 8 s and peaks at 1.9 GB, against 3 s and 1.5 GB. Build:

    python scripts/sa_joint/export.py models/sa_joint/jn_jktrain_T3_s0.pt training_sa_mp2_sub_s1/model-best \
        training_sa_arcfactored_rl3_s0 models/sa_joint/rl3ev_s0.npz --unary .5 --scale .6 \
        --evidence corpus_sa_mwt_rl3_norm/train.csl_mwt.spacy
    python scripts/seal_sa_arcfactored.py --checkpoint training_sa_arcfactored_rl3_s0 \
        --joint-reading models/sa_joint/rl3ev_s0.npz --out training_sa_joint_ev_s0_graft

**Release checks (2026-12-20; wheel 0.6.0 built locally, NOT released).** MISC rules, mean F of three seeds (transition / scorer / this arm):
Reported test 70.2 / 67.5 / 66.5 and dev 61.2 / 64.7 / 64.3, so the order is not stable; Idiom 62.9 / 62.5 / 62.4; InIdiom 67.2 / 67.2 / 67.1.
The installed wheel, with no repo code on its path, gives the same head, label and FEATS as the repo pipeline on all 20 619 test tokens.
Two defects found and fixed: a double daṇḍa carried `Case=Acc` (in every earlier arm too), and the wheel metadata quoted the scores of the base
transition parser. ⚠ A full-pipeline LAS that counts the treebank's elided `_` tokens reads 1.5 low, because `clause_parser` takes `_` for punctuation.

### Where the errors are, by construction (dev, final model)

| | tokens | UAS | LAS | share of errors |
|---|---|---|---|---|
| all | 23 862 | 73.5 | 61.1 | |
| subject of a verb | 1 565 | 82.7 | 74.2 | 4.3 % |
| subject of a nominal predicate | 800 | 53.7 | 39.5 | 5.2 % |
| root that is a verb / is not | 2 199 / 797 | 96.4 / 69.0 | same | 0.8 / 2.7 % |
| participle | 958 | 59.4 | 43.5 | 5.8 % |
| `conj:coord` with no conjunction | 1 194 | 52.9 | 44.7 | 7.1 % |
| nominative `mod` | 609 | 49.2 | 27.9 | 4.7 % |
| locative `mod` | 376 | 68.1 | 33.7 | 2.7 % |
| *iti* itself | 768 | 68.5 | 62.0 | 3.1 % |
| adverbs and particles | 4 214 | 74.4 | 66.5 | 15.2 % |

The root decides much of the rest: LAS is 67.8 in sentences whose root is right (75.2 %), 54.2 where the parser adds a root (13.9 %) and 32.7 where it
picks the wrong one (10.9 %). 31.0 % of tokens are wrong for all three seeds, and in two thirds of those the three make the SAME mistake.
2.6 points are the right head and relation with only the `@subtype` wrong. Raw text loses 4.6 points to segmentation.

### `iti`, `hi`, and joined sentences (2026-12-20)

**Where `iti` attaches is a rule of the annotation.** Its complement is the last UNIT of the quotation, not the quotation. Where the quotation has
several units, `iti` takes the place of the last one in their chain, with the relation that unit would have had: `flat` in a quoted mantra (48 % of training `iti`;
complement the previous word and head the word before that, 100 % of 2 229), `parataxis` between clauses (10 %), `cc` or `conj:coord`
(4 %). The FIRST unit, not `iti`, then attaches to the verb. Only for a quotation of one unit does `iti` itself attach to the verb of saying.
Dev UAS on `iti`: flat chain 88.2, directly to the left 67.1, to the right 65.2, parataxis chain 34.5 (there the parser mostly picks the verb of saying).

**`hi` and `vai` say which side the predicate is on**, more than that there is no verb (36 % and 53 % of their clauses are verbless, against 26 %).
In verbless training sentences the word before the particle is the predicate if it is an adjective (101 of 111) or a noun followed by a pronoun (48 of 57),
and usually if it is a noun followed by a noun (231 of 302); after a pronoun the predicate follows (132 of 153).

**Two sentences parsed as one** cost 4.4 LAS here, 4.0-4.6 with the scorer and 7.0-7.6 with the transition parser: every parser trains on single sentences.
No standard metric shows it. `scripts/sa_joint/joined.py`.

### `iti` over the whole quotation, and training on joined sentences (2026-12-20)

**Ruled by Siva: `iti` governs the whole quotation**, not its last unit as in the treebank (above). `scripts/sa_iti.py` is the rule,
`build_sa_iti_corpus.py` writes `corpus_sa_mwt_rl4_norm` from `rl3`, `sa_iti_conllu.py` converts the files the evaluators read and moves
`Reported=Yes` with the attachment. 2 645 / 382 / 363 quotations change in train / dev / test. `gold/sa_iti_roots.tsv` holds 39 chains, read one by one,
that run on into the narrative or into an earlier quotation. `iti` closing a list as `cc` is untouched. **Scores on these labels do not compare with those above.**

**Joined sentences**: `train_arcfactored.py --join 0.5` shows each document half the time as runs of 2-3 sentences with one root each. Alone it
splits single sentences (dev root set right 74.8 -> 65.7 %); `root_penalty` 1.5 at decoding, tuned on single and joined dev sentences together, undoes that.

Three seeds each, gold tokens, the first two rows with `sa_iti.py` applied to the output of parsers trained on the old labels:

| test LAS | Vedic, single | Vedic, joined pairs | UFAL | UAS on `iti` |
|---|---|---|---|---|
| transition + rule | 56.42 | 48.16 | 45.75 | 69.1 |
| joint + rule | 59.36 | 54.99 | 48.86 | 60.8 |
| joint, retrained | 60.12 | 55.67 | 48.18 | 75.4 |
| **joint, retrained, `--join`, penalty 1.5** | **60.10** | **57.55** | **49.26** | **75.9** |

Through the whole pipeline from raw text: 55.37 retrained, 55.36 with `--join`. `Reported` F 85.9 on test, 80.3 on dev; `Idiom` 61.9 on test. The rise in `Reported`
(66.5 on the old labels) is mostly the annotation becoming regular, since the mark is now on `iti` in 133 of 151 cases.
`scripts/sa_joint/chain4.sh` trains all of it, `eval4.py` scores it.

### Second error analysis: the joined-sentence parser (dev, three seeds, 2026-12-20)

LAS 61.1 on single sentences. Of all tokens 12.5 % have the right head and the wrong label, 6.3 % the reverse, 20.1 % neither. What each part is worth, by FIXING it and decoding
the rest again (`scripts/sa_joint/oracles.py`):

| given for free | LAS | LAS on the other tokens |
|---|---|---|
| nothing | 61.1 | |
| gold POS and FEATS | 65.7 | |
| the gold root | 63.9 | 57.1 -> 58.7 |
| gold heads of `iti` and of the quotation | 62.7 | hardly moves |

- **Joined pairs**: 51 % of pairs are still connected into one tree (68 % before). LAS is 64.7 where they are kept apart and 53.8 where they are not. Two verbal
  sentences are connected 40 % of the time, pairs with a verbless one 59-69 %. The commonest false link is `mod` (41 %).
- **`parataxis` F fell 31.8 -> 22.1, and joining caused it** (the single-sentence parser on the same labels has 31.8): two clauses side by side now look like two sentences.
- **`iti`**: UAS 72, LAS 61. `iti` linked by `parataxis` (18) is never right, nor is the label on an object predicate (`comp:pred` right of `iti`, 12).
- **Quoted mantras**: a quotation is chained by `flat` or parsed, by a convention that goes mostly by TEXT (the majority for the text is right for 80 % of dev quotations).
  The parser starts one way and finishes the other in 12 % of them; those tokens score 33-40, against 87 for a mantra chained throughout.
- **Particles**: where `vai`, `hi` or `ca` is wrong, it is mostly because the clause head is (22 of the 29 points for `vai`). `yat` is different: LAS 32, and its subtype is the annotators'
  reading of the clause (cause, condition, time) on about 30 % of its tokens.
- **Consistency of the treebank**: 40 dev sentences of 6+ words also occur in train; the two annotations agree on 88.9 % of head+label pairs (95.1 % of heads).
  The parser scores 76.2 on them. Small sample, and copied annotation would raise it.

### The editorial marks, read rather than cut at (2026-12-20)

The treebank records the punctuation of its source editions in MISC (`Punctuation=fullStop|comma`), which `spacy convert`
drops, so no parser here had seen it. `scripts/build_sa_marks.py` writes it beside each corpus (`*.marks.json`). In the
training set 90 % of sentences end in a full stop, and 14 % have one INSIDE (often between a verb and the mantra it quotes). So a
full stop is strong evidence of a boundary and not a rule, and cutting at each one, as `clause_parser` did, destroys those trees.

The marks are a channel, not tokens: each token sees the marks beside it, and each candidate arc the marks it crosses
(`scripts/sa_clause_cues.py`). A quarter of training items have them hidden, and joined items run to 2-5 sentences. A parser
that reads marks (`meta["marks"]`) is handed the WHOLE text by `clause_parser` and decides where sentences end.
Built by `scripts/sa_joint/chain5.sh`; root penalty 1.0, chosen on dev. Test LAS, mean of three seeds:

| | before | reads marks |
|---|---|---|
| gold tokens, single sentences | 60.10 | **61.03** |
| gold tokens, pairs | 57.55 | **59.73** |
| gold tokens, runs of 5 (before: whole / cut at full stops) | 55.17 / 56.84 | **58.87** |
| gold tokens, runs of 5, marks removed | 55.17 | 54.82 |
| raw text with dandas, single (assembled pipeline) | 52.43 | **56.16** |
| raw text with dandas, runs of 5 | 52.17 | **54.12** |
| raw text without dandas, single | **55.36** | 54.90 |
| raw text without dandas, runs of 5 | **50.67** | 50.21 |
| UFAL (494 tokens) | 49.26 | 49.80 |

The raw rows are `scripts/sa_joint/eval_marks_raw.py`. The 55.36 usually quoted for raw text was measured WITHOUT dandas; with them the
old pipeline did 52.43. Text with no marks costs the new parser about 0.4. `Reported` F 85.9 -> 87.3 on test (dev 80.3 -> 79.8);
`Idiom` F 61.9 -> 61.3.

**Explicit clause cues added nothing** (`--cues`; `NEGATIVE-RESULTS.md`). Nor did givenness as a cue to the subject of a verbless clause.

### The same, for the joint model without verb evidence

26.6 % of tokens have the wrong head and 12.8 % the right head with the wrong label; 31 % are wrong for all three parser seeds. LAS is 48.0 on the
Ṛgveda, 51.7 on the other mantra texts and 62-65 on prose; 38.0 on crossing arcs. Merging `udep`, `mod` and `comp:obl` would give 65.0.
LAS is 68.5 where a word and its head are both read correctly and 41.2 where only the word is misread. Of the 4 204 readings
still wrong, 35 % were not among the candidates. ADJ against NOUN (751) is the largest confusion, and only a fifth of it is on lemmas the treebank tags both ways.

**Bare instrumental `udep` is not an unmarked `mod@instr`.** The two are about as frequent (2 045 and 2 354), which looks like inconsistent
annotation. But of 45 bare ones read by hand, more than a third are not instruments: agents (*brahmaṇā abhipannam*), companions
(*ādityena … samabhavat*), selected complements (*paśubhiḥ* under pṛ, *medhena* under samardhay) and times. They stay `udep`.

### Verbs that select their oblique (ruled 2026-12-20)

By default `@goal` and `@path` become `comp:obl` and the other subtypes `mod`. Four verbs override that, subtyped or bare, also under a preverb
(`SA_OBLIQUE_VERBS` and `sa_verb_label` in `relabel_ext.py`):

| verb | oblique | tokens newly `comp:obl` |
|---|---|---|
| pratiṣṭhā "stand firm in", pratiṣṭhāpay "establish in" | locative | 120 + 26 |
| hu "offer into" | locative, except time and place of the rite | 79, beside 104 `@goal` |
| muc "release from", and pra-, vi-, vipra-, nir-, sampra-muc | ablative, or anything tagged `@source` | 47 + 25 |
| bhī "fear" | ablative, or anything tagged `@source` | 20 |

**The null-instantiation check.** The question was whether an unexpressed oblique is definite (DNI: the context must supply
the referent), indefinite (INI: just "something") or free (FNI: either, by context). Readings are one reader's, of the Vedic
instances with no overt oblique, unclear cases left out.

| verb | overt | definite | indefinite or generic | best fit |
|---|---|---|---|---|
| muc | 49 of 101 | 7 | 0 | DNI |
| hu | 255 of 976 | about 30 of 45 read | 8, all generic | DNI by ritual convention (BhārŚS 1.1 states the default fire) |
| bhī | 22 of 59 | 3 | 6 | FNI (BĀU 1.4: *saḥ abibhet*, then *kasmāt nu bibhemi*) |
| pratiṣṭhā | 126 of 171 | 7 | 12 | FNI, or a separate sense "be stable" |

Null instantiation presupposes an argument, so INI or FNI is no evidence for `mod`.

**hu is decided token by token.** `gold/sa_hu_locatives.tsv` holds all 111 bare or `@lmod` locatives with a reason: 79
`comp:obl`, 26 `mod` (12 of time, 11 of place, 3 whose verb is hve "call", mislemmatised as hu) and 6 left `udep` as unclear.
A locative that is not in the table stays `udep`; nothing is guessed from its case.

**Checked against published translations (Rigveda only).** Jamison and Brereton render the ablative of muc and bhī as the
source or the thing feared in every Rigvedic token the rule relabels but one: *sthātúḥ* at 1.58.5 is the subject ("The still and the moving
fear"), so it stays `udep` (`SA_VERB_EXCEPTIONS`). They also read *juhvé* at 4.37.3 as hu "offer", not hve. Thomson's *Ancient
Sanskrit Online* (with Slocum) says √bhī "takes the ablative" (lesson 8, on 8.47.18). The sūtras and Brāhmaṇas are unchecked.

**Not covered:** other verbs of the same classes (trā, 4 tokens) and prefixed hu (prahu, āhu, 2 tokens).

## A separate tagger for the joint model (measured 2026-12-21, NOT in the packaging default)

`scripts/sa_joint/tagger.py` replaces the spaCy tok2vec tags the parser reads: hashed word and suffix embeddings,
character convolution, the analyser's candidates, `Compound` and the editorial marks, into a 2-layer BiLSTM, with one
output layer for the treebank and one for DCS (their conventions differ, and 92 % of the old tagger's training tokens
are DCS). Lemmas come from a second head. `tagdata.py` builds the data, `foldtag.py` tags the parser's training set with
five nets that never saw the sentence (83.7 % of full readings right there, 83.7 % on dev), `chain6.sh` runs the rest.

Three parser seeds, one tagger seed, gold tokens, root penalty 1.0 chosen before test was scored:

| | dev, old tags | dev, new | test, old tags | test, new |
|---|---|---|---|---|
| LAS, single sentences | 61.90 | 62.38 | 61.03 | **62.04** |
| LAS, pairs | 60.61 | 61.07 | 59.73 | **60.65** |
| LAS, runs of five | 59.53 | 59.94 | 58.87 | **59.67** |
| LAS, runs of five, no marks | 55.66 | 56.18 | 54.82 | **55.89** |
| full reading right (single) | 82.7 | 84.6 | 82.5 | **84.7** |

- Most of the dev gain needs no retraining: the new tags in the OLD parser already give 62.23.
- UFAL (60 sentences, 494 tokens) is inconclusive: LAS 49.80 -> 49.87, seeds -1.8, -0.2, +2.2, but UAS 68.9 -> 66.2.
  Its tags are mixed (Case +2.5, lemma +3.2, Tense +21.6; UPOS -0.8, Gender -1.8, VerbForm -3.3).
- Ceiling, dev: gold readings in this parser give LAS 66.70 (+4.3), gold lemmas +0.15. Readings are worth more work, lemmas not.
- Unary weight and scale of the joint model are flat: 12 settings, seed means within about 0.35 LAS.
- Still to do before it can ship: a torch-free runtime, wheel size, peak memory on a long call, raw text,
  `Reported` and `Idiom`. `seal_sa_arcfactored.py` refuses this joint model beside the old morphologizer, rightly;
  `eval6.py` attaches it for research only.

### Third error analysis: the new tagger and the retrained parser (dev, three seeds, 2026-12-21)

`scripts/sa_joint/dump7.py` parses dev twice, with predicted readings and with gold readings given; `errors7.py` compares.
LAS 62.4: 12.6 % of tokens have the right head and the wrong relation, 25.0 % the wrong head. Gold readings give 66.7, but they
remove only **12 % of the head errors**; the rest of their gain is in relations (subject/object/`det`/vocative/dative).
The head errors are structural:

- **One level too high (23 % of head errors)**: a nominal modifier goes to the verb instead of its noun (gold noun, chosen
  verb in 45 % of them): `mod` NOUN/ADJ, `det` PRON, `conj:coord`. Agreeing case does not stop it (*suhṛde brāhmaṇāya
  prayacchati*: *suhṛde* to the verb).
- **One level too low (20 %)**: a particle or adverb (`discourse`, `mod` ADV) goes to a noun instead of the verb.
- **Roots (20 %)**: 77 % of sentences have the right root set; an extra root (12.5 % of sentences, LAS 55) or the wrong
  word (10.3 %, LAS 34) take the rest, mostly between nouns in verbless sentences.
- In another clause 14 %, arc reversed 11 %. UAS falls with gold arc length: 82 (adjacent), 67, 60, 44 (8+ words).

Relations: `mod` is 32 % of all errors; `udep` (the tokens returned to `udep` by ruling) scores 13.8 because the parser
calls them `mod`, 5.7 % of errors; then `comp:obl` against `comp:obj`/`mod`, `comp:pred` (LAS 38) against subject/object.
Against the second analysis (same constructions, same counts): subject of a verb 74.2 -> 77.3, of a nominal predicate
39.5 -> 46.4, participles 43.5 -> 48.4. 29 % of tokens are wrong for all three seeds, 63 % of those the same way.

### Valency slots and syncretism in agreement (2026-12-21)

- **Valency** (`ArcFactoredParser._fill_slots`, `meta["valency"]`, decode only): a head has at most one `subj`, `comp:obj`,
  `comp:pred`, `comp:aux`, and one `comp:obl` per case. In train 0.0-0.3 % of heads have two (verbs and non-verbs alike);
  the decoder gave 5.3 % of dev verbs two subjects and 5.8 % two objects. Where a slot is filled twice, every choice of
  keeper is decoded and the best whole tree is kept (`choose: "tree"`); the others lose that slot on that head. Hard and
  soft penalties, and keeping the best-scoring arc instead of the best tree, are all within 0.1 on dev.
- **Syncretism** (`--tags` with a fourth field, `scripts/sa_joint/candtags.py`; `newtag.cands`): agreement counts the
  best match over every (Case, Number, Gender) the tagger gives probability >= 0.1. 19.1 % of tokens have more than one.
  True heads agree fully 40.1 -> 45.5 %, other nominals 12.2 -> 14.5 %. Needs retraining.

LAS, gold tokens, three seeds (chosen on dev: both, keeper by tree):

| | dev single | dev pairs | dev runs of 5 | test single | test pairs | test runs of 5 | UFAL single |
|---|---|---|---|---|---|---|---|
| new tagger | 62.38 | 61.07 | 59.94 | 62.04 | 60.65 | 59.67 | 49.87 |
| + valency | 62.69 | 61.44 | 60.21 | **62.27** | **60.84** | **59.82** | 49.93 |
| + syncretism | 62.57 | 61.37 | 60.46 | 61.70 | 60.44 | 59.53 | 48.99 |
| + both | 62.77 | 61.56 | 60.69 | 61.98 | 60.82 | 59.91 | 49.26 |

Valency raises every seed on dev and on test. Syncretism does not hold up: on dev single sentences only one seed of three
rose, and on test it costs 0.3. The displaced words are the limit of valency: of 917 changed tokens (dev, seed 0, keeper
by arc score) 275 became right and 217 became wrong, and many land on another wrong head (70 became extra roots).

### Competing heads in the agreement bias (2026-12-21)

`--competition` (`train_arcfactored.competition_buckets`): the agreement bucket of each (head, dependent) also says what the
other candidates are: the class of this head (verb, nominal agreeing fully, other nominal, other), whether it is the
nearest of its class on its side, whether a fully agreeing nominal exists elsewhere and whether nearer, and whether a verb
is nearer. 49 codes x 5 agreement levels, per relation; checked against a plain-loop definition on 400 sentences.
Three seeds, chosen on dev with valency (keeper by tree):

| LAS | dev single | dev pairs | dev runs of 5 | test single | test pairs | test runs of 5 | UFAL single |
|---|---|---|---|---|---|---|---|
| new tagger + valency | 62.69 | 61.44 | 60.21 | 62.27 | 60.84 | 59.82 | 49.93 |
| + competing heads | **62.91** | **61.71** | **60.63** | **62.53** | **61.40** | **60.32** | 49.06 |
| (competing heads, no valency) | 62.71 | 61.46 | 60.33 | | | | |

Test seeds: single 62.33 / 62.88 / 62.38 against 62.34 / 62.29 / 62.19; joined sentences up on every seed. UFAL (60
sentences) falls 0.9. **It did NOT fix the error it was built for**: nominals hung on the verb above their noun, 363 -> 370
per seed (dev). The gain is diffuse: `udep` +29 tokens per seed (mostly the relation), `flat` +24, heads of `comp:obj`
+27 and `subj` +12; `mod` -20, `conj:coord` -12. Nominal and pronominal dependents gain, verbs and particles lose.

### Is the treebank consistent about agreeing nominals? (2026-12-21)

`scripts/sa_joint/agreepairs.py`, `agreepairs2.py` (train gold; dev parses of the competing-heads arm with valency).

- **Word order decides, and the treebank follows it.** A nominal that agrees fully with a noun depending on a verb goes
  to the NOUN when it stands right before it (object 94.5 %, subject 86.9 %) and to the VERB when it follows with a gap
  (95-98 %). Where the treebank is clear the parser follows it: e.g. after a subject with a gap, 1 165 of 1 409 dev
  tokens on the verb as in gold, 8 on the noun.
- **The errors sit where the treebank itself is split.** Before a subject with a gap the treebank takes the noun 82.4 %;
  the parser takes the verb for 29 of 106 such dev tokens (27 %). Before an adjacent subject (86.9 % noun) it takes the
  verb for 18 of 119. Many are Nominative adjectives that read as either attributive or depictive (*dakṣiṇata udaṅ-mukhaḥ
  'vatiṣṭhate*), or coordinated pronouns (*tāṃś ca ... kāmāṃś ca*).
- **The same lemma pair** in the same case and order (3 616 pairs seen twice or more) gets the majority annotation 85.4 %
  of the time; 31 % of such pairs are annotated more than one way. Most of the mixed ones are pronoun pairs whose
  structure genuinely differs (correlative *yad ... tad*, *tad etad*); a few are not (*deva savitṛ* Nom: 27 not linked,
  15 linked).

So these errors are mostly attributive-or-depictive and discontinuous-phrase decisions that the treebank makes 80/20 by
reading; there is no clear inconsistency to correct. Only the pronoun pairs and a few names (*deva savitṛ*) would need
a ruling.

### Against the released 0.4.2 (2026-12-21)

Vedic test, single sentences, gold tokens, `eval6.py` (0.4.2 at root penalty 0, as released; one seed):
released 0.4.2 UAS 65.26 / LAS 51.20 on the CURRENT labels (it was trained on the old ones; on its own labels the
table above has 69.19 / 55.86); new tagger + competing heads + valency, three seeds: UAS 74.92 / LAS 62.53.
0.4.2 cannot be compared on joined sentences in this harness (it reads no marks; the shipped pipeline splits at them).
Raw text through the whole pipeline is not measured for the new setup: its tagger has no torch-free runtime yet.

### Sentence-root errors, by kind (dev, current best, three seeds, 2026-12-21)

Extra roots, 429 sentences per seed: a clause inside a quotation 13.5 % of the extra roots, a second main clause with no
conjunction 12.2 %, `parataxis` 10.7 %, a subordinate verb (`mod`) 10.1 %, a gapped second conjunct with no verb 9.4 %
(*sapta vīrāso 'dharād ud āyan aṣṭa uttarāttāt*), the subject of a verbless predicate 8.9 % (*ākāśo hy eva ebhyo
jyāyān*), other nominals and particles the rest. Wrong root word, 298 sentences per seed: verbless sentences where the
parser picks the wrong nominal 55 %; a verb root lost to a non-verb 15 %; and 10 % where gold promotes a nominal over an
OVERT verb, which becomes `orphan` or `conj:coord` (*śunaṃ vāhāḥ śunaṃ naraḥ śunaṃ kṛṣatu lāṅgalam*: root *vāhāḥ*;
*upāṃśv etāni havīṃṣi bhavanti*: root *havīṃṣi*, *bhavanti* `orphan`). The last group looks like annotation to rule on.

### A clause-boundary classifier, and sentence boundaries charged to the parser (2026-12-21)

`scripts/sa_joint/clauses.py` defines clauses on any tree (a clause head is a root, a finite verb or absolutive,
`parataxis`, a `@relcl/@tcl/@ccomp/@cond/@lcl/@crel/@concess` dependent, `conj:coord` of a clause head, or a quotation
under *iti*); 16.9 % of dev gaps are clause boundaries. `cbclf.py` (model in `cbmodel.py`, one seed) labels each gap
none / clause / sentence from hashed NORM and lemma, the tagger's reading (held-out tags for train), `Compound` and the
marks, over runs of 1-5 sentences with marks hidden on 30 % of training runs. Dev, F (`cbcmp.py`, parser = competing
heads + valency, three seeds):

| | parser's own tree | classifier |
|---|---|---|
| clause boundaries, single sentences | 67.2-70.0 | 73.6 |
| sentence boundaries, runs of 5 | 68.1-70.4 | 87.8 |
| sentence boundaries, runs of 5, no marks | 45.7-47.8 | 61.3 |

Used at decode only (`meta["cb_alpha"]`, `doc.user_data["sa_cb"]`): every arc pays the weight times the summed
sentence-boundary probability of the gaps it crosses. Weight 2 chosen on dev (1, 4, and confidence floors 0.5-0.9 tried;
a floor never removed the cost on single sentences). LAS, three seeds:

| | dev single | dev runs of 5 | dev no marks | test single | test runs of 5 | test no marks | UFAL runs of 5 |
|---|---|---|---|---|---|---|---|
| competing heads + valency | 62.91 | 60.63 | 56.56 | 62.53 | 60.32 | 56.07 | 45.61 |
| + boundary charge | 62.80 | 61.43 | 57.71 | 62.43 | **61.08** | **56.84** | **46.63** |

Runs gain on every seed of dev and test; single sentences lose about 0.1, from false boundaries the classifier is sure of.
Raw text arrives as runs, so the gain is the one that matters; it still has to be measured end to end.

Two ways of feeding the classifier into the parser itself, neither better (dev, three seeds; test not scored, since
nothing changed the choice):

- **A clause-crossing score at decode** (`meta["cl_lambda"]`, table from `scripts/sa_joint/cltable.py`): each arc adds
  lambda times the log-odds, per label, of crossing as many predicted clause boundaries as it does, on top of the
  boundary charge. Single sentences 62.73 / 62.62 / 62.47 at lambda 0.1 / 0.25 / 0.5 against 62.80; runs flat. The
  parser already places clauses about as well as a fixed per-label table can, and the table only competes with it.
- **Predicted boundaries as a trained input** (`train_arcfactored.py --cbp`, `meta["clb"]`): each arc bucket of the
  marks channel is split by the number of likely clause boundaries (0-3) and sentence boundaries (0-2) it crosses
  (13 x 12 bins). Training documents get predictions from five classifiers each trained without their fold
  (`cbclf.py --fold`, `cbpred.py`), so training sees boundaries as noisy as test will.

| dev LAS | single | runs of 5 | runs, no marks |
|---|---|---|---|
| competing heads + valency | 62.91 | 60.63 | 56.56 |
| + boundary charge (current) | 62.80 | **61.43** | 57.71 |
| trained on predicted boundaries | 62.81 | 60.64 | 57.12 |
| trained on predicted boundaries + charge | 62.65 | 61.30 | **57.83** |

Trained, the boundaries help only where the marks are missing (+0.56 without the charge, +0.12 with it), and the charge
alone does as much. The current setup stays: competing heads + valency + the boundary charge at weight 2.

### Where the errors of the current best setup are (2026-12-21)

Competing heads + valency + boundary charge 2, dev, three seeds (`scripts/sa_joint/dump9.py`, `errors9.py`; texts and
layers from the `# citation_text` / `# layer` comments of `sa_vedic-sud-dev.csl_mwt.conllu`, which align one to one).
The breakdown by relation and construction on single sentences is the one above (third error analysis): this setup only
adds the charge, which moves single sentences by 0.1.

- **Verse is the weakest register.** LAS on single sentences by layer: 1-RV 50.9, 2-MA 55.0, 4-PL 63.5, 5-SU 66.8, 3-PO 67.4.
  The Rigveda alone is 14 % of dev tokens and 19 % of the errors (LAS 51.1; then BĀU 59.5, AVŚ 59.8). Verse has the same
  share of training tokens as of dev (1-RV 7.2 % against 7.9 %, 2-MA 18.9 % against 14.4 %), so it is harder, not rarer.
- **Joining costs 1.5 LAS with the marks and 5.2 without.** Per seed, 942 tokens go wrong only in runs and 613 go right
  only in runs. Of the 942, 190 take a head in another sentence, 395 a different head in their own sentence, 238 change
  only the label, and 118 make or lose a root. Without the marks, 620 take a head in another sentence. In runs with the
  marks, 73.9 % of gold sentences come out with one root and no arc leaving; 13.9 % have extra roots, which single
  sentences have as often.
- **By relation, runs with marks:** `mod` 32 % of errors, `comp:obj` 11 %, `subj` 9.5 %, `conj:coord` 8.4 %, `udep` 5.3 %
  (a label the treebank leaves undecided; mostly predicted `mod`), `comp:obl` 5.2 %, root 4.7 % (85.6 against 90.3 on
  single sentences). `flat` is the only relation that gains from runs (74.4 to 78.7).

### Packaging the current best: 0.7.0 (2026-12-21, RELEASED on `sa-v0.7.0`)

The arm is competing heads + valency (keeper by tree) + the boundary charge (weight 2) + the correlative codes, parser seed 0
(the best seed on dev in every condition). Two networks that only ran under torch now run in numpy (`scripts/sa_tagger.py`):
the BiLSTM tagger as `sa_tagger` and the clause-boundary classifier as `sa_clause_bounds`, both before the parser, weights
stored as float16 (`scripts/seal_sa_tagger.py` refuses unless the twin matches torch: same reading on 3 252 of 3 252 dev
tokens, lemma script on all but one). The parser reads its readings from `meta["reading_pipe"]`; `seal_sa_arcfactored.py
--tagger --clause-bounds --cb-alpha 2 --valency` builds `training_sa_rl4tkr_release_s0`, and `package_sud.sh sa` now
defaults to it. The sealed arm alone reproduces the harness: dev 63.23 / 61.80 / 58.27 against 63.22 / 61.81 / 58.27.
`tok2vec`, `morphologizer` and `lemmatizer` still run; `sa_tagger` overwrites what the last two write.

Whole wheel against the local 0.6.0, test (raw rows `eval_marks_raw.py`; the rest gold tokens):

| | 0.6.0 | 0.7.0 |
|---|---|---|
| raw text with dandas, single sentences | 50.18 | **57.33** |
| raw text without dandas, single | 52.23 | **56.24** |
| raw text with dandas, runs of 5 | 49.74 | **56.06** |
| raw text without dandas, runs of 5 | 44.88 | **52.49** |
| gold tokens, whole pipeline | 55.63 | **59.71** |
| `Reported` F (gold of the *iti* generation; dev) | 65.0 (64.4) | **85.3** (79.9) |
| `Idiom` F | 63.1 | **76.4** |
| UFAL, 1 843 tokens (the README set): LAS / UAS | **52.41 / 68.04** | 51.49 / 66.36 |
| UFAL, of which the 494-token holdout | 48.18 | **50.61** |
| UFAL, the other 1 349 tokens | **53.96** | 51.81 |
| UFAL UPOS / lemma | **74.6 / 70.1** | 70.9 / 66.3 |

**Classical prose got worse, and tagging is why.** The tagger was trained on the Vedic treebank and DCS and every choice
was made on Vedic dev; the 494-token holdout checked along the way is the part of UFAL where the new arm does better.
Released anyway by user decision (2026-12-21). Weighting classical text in the tagger is the obvious next step.

Costs: wheel 33 -> 74 MB; peak RSS about +90 MB (562 MB after one short parse; 1.47 GB on a 3 000-token call); long texts
about 4x slower (3 000 tokens in 27 s), almost all of it the valency step re-decoding the whole text once per conflicting
slot. Found while packaging: the tagger had loaded a second copy of the analyser module and with it a second vidyut
dictionary (+236 MB), and its first pass gave dandas lemmas such as `s`; both fixed before the build. The Devanagari
rendering of *īḷe* as ईऌए is unchanged from 0.6.0.
