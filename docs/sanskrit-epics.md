# Complete SUD annotation of the Rāmāyaṇa and Mahābhārata — status (2026-09-28)

Consolidated write-up of the pilot investigation into fully SUD-annotating the DCS Rāmāyaṇa/
Mahābhārata text (`assets_dcs/dcs/data/conllu/files/{Rāmāyaṇa,Mahābhārata}/` — CC BY 4.0, FORM/
LEMMA/morphology only, no dependency syntax at all today). Plan file:
`~/.claude-sf/plans/declarative-coalescing-flamingo.md`. Read this before extending any of it — the
central open question (which parser to trust) is not resolved, and the numbers below are the reason.

## What's built and works today, independent of which parsing method wins

- **`scripts/annotate_dcs_epic.py`** — raw DCS chapter text → tokenised/tagged/lemmatised, via the
  released `sa` wheel's own front end (confirmed: `nlp(raw_text)` genuinely works end-to-end, not
  gold-token-only). Ran the full Bālakāṇḍa pilot slice (76 chapters, 3,939 sentences) in **99
  seconds**. Token-count mismatch vs. DCS's own segmentation: 12.9% of sentences — in the expected
  range of `docs/sanskrit.md`'s ~20% classical-text CSLiser figure, recorded per-chapter, not
  force-aligned away.
- **Per-token confidence on the arc-factored decoder** — `scripts/sud_arcfactored_parser.py` now
  exposes `Token._.parse_conf` (head margin, label confidence, top-3 alternative heads), additive
  only, verified byte-identical parser OUTPUT against the unedited decoder on 300 real Vedic dev
  sentences (0/3,285 token mismatches). One real bug found and fixed along the way: `clause_parser.py`
  rebuilds the `Doc` per sentence and was silently wiping this new extension (CLAUDE.md's own
  documented hazard — "anything that rebuilds a Doc owns carrying EVERY annotation" — caught a sixth
  time, this time before shipping anything).
- **Translation alignment** — Griffith's Rāmāyaṇa (Project Gutenberg #24869, 1870–74, public domain)
  fetched and parsed into Book I (Bālakāṇḍa, 75 printed cantos). **Verse-level alignment against
  DCS's own `sent_counter` does not hold up** (52% clean, 40% off-by-a-few-verses, 8% outright wrong
  on hand-check — the exact failure mode the lzh Analects/Legge pilot already found once). **Canto-
  level alignment does hold up** (8 hand-verified anchor points across the book, clean and
  unambiguous each time) — usable as coarse "this canto's English translation is: ..." context, never
  as a per-verse ground truth. `assets_epic_translations/pilot_alignment_canto_level.json` has the
  full 76-sarga table; 7 entries in the Griffith-41–47 span are flagged low-confidence
  (interpolated across an unlocated DCS-sarga merge) and need a manual check before relying on them.

## The central open question: which parser annotates the epics

The plan's original design was for **Jev (TypeSafe's System One) to make every head and relation
decision itself** — arc scores from independent per-token `Choice` questions, decoded into a tree
via the existing `scripts/sud_cle.mst` (Chu-Liu/Edmonds), reusing the same division of labour the
arc-factored decoder already uses between its neural scorer and MST. This was built
(`scripts/jev_parse_sa.py`) and works mechanically — but validated against real gold, it is
meaningfully behind the existing purpose-built neural parser, and **giving it more context did not
close the gap**:

| condition (Vedic dev, n=20, gold tags) | UAS | LAS |
|---|---|---|
| UPOS only | 0.62 | 0.44 |
| + predicted MORPH | 0.61 | 0.40 |
| + **gold** MORPH/LEMMA (the real deployment input — DCS ships gold tagging) | 0.63 | 0.44 |
| neural parser, same gold input | 0.80 | 0.70 |

**On UFAL (classical prose — the register actually closest to the epics, not Vedic hymn/liturgical
verse), the gap narrows but does not close**, and importantly the *neural parser itself degrades
off its home register*:

| UFAL test, gold tags (n=20) | UAS | LAS |
|---|---|---|
| Jev | 0.66 | 0.43 |
| neural parser | 0.73 | 0.60 |

(The released README's own UFAL figure, 52.2 UAS / 37.3 LAS, is a *different* measurement condition
— full deployed pipeline, gold-preproc, not the isolated bare-parser-with-gold-tags test above. Both
point the same direction: UFAL is measurably harder than Vedic for this parser family, which matters
directly for the epics, since Bālakāṇḍa-style narrative prose sits closer to UFAL than to Vedic.)

### Every alternative tried to close the gap, tried and found wanting

- **reflex (TypeSafe's open-weights System One clone) via OpenRouter**: **architecturally
  incompatible**, not just inconvenient. Its core mechanism (shared-KV-cache multi-branch forward
  pass, raw restricted-logit readout, gradient-based LoRA calibration) has no analogue in any hosted
  chat-completions API — confirmed by reading its source, not assumed.
- **reflex run for real, natively, on skmm via MPS**: genuinely got it working (a real PyTorch
  MPS thread-safety segfault found and worked around — load on CPU, then one synchronous `.to("mps")`
  call). Real logit-derived probabilities confirmed (e.g. a smoke-test distribution of
  `{blue: 0.999, green: 0.001, red: 0.0001}`, not an approximation). Result on the Vedic gold-tag
  sample: **UAS 0.35, LAS 0.25** — worst of every method tried. A frozen 4B general-purpose model
  calibrated for MMLU-style tasks isn't equipped for Sanskrit dependency parsing.
- **qwen3:8b / qwen3:32b via Ollama on skmm** (this project's own established Sanskrit relabel
  model, and a larger sibling): UAS 0.40/0.44, LAS 0.22/0.31 on the same sample. Worse than Jev.
  Ollama exposes no logprobs at all (checked both native and OpenAI-compatible endpoints), so these
  runs use a crude one-hot probability stand-in, which likely compounds a real capability gap with a
  weaker MST-decode signal.
- **Reasoning-enabled Ollama** (`think: true`): works mechanically (Ollama cleanly separates
  `thinking` from `response`), but costs **~13 seconds per single question** — roughly 40× the
  no-think mode this project's `disambiguate_pp.py` convention already uses. Not run at validation
  scale; the latency alone is likely prohibitive at epic scale (tens of thousands of sentences × ~15
  questions each).
- **A DCS-Sanskrit-BERT feature channel on the existing neural parser** (targeting the register gap
  directly, on the *winning* parser rather than chasing an LLM replacement): built following the
  proven lzh-SikuBERT pattern exactly (`scripts/build_lzh_sikubert_vectors.py` as template), with a
  new `bertvec` channel added to `sud_arcfactored_parser.py`/`train_arcfactored.py`/
  `sud_joint_biaffine.py`, gradient-checked, additive-only. Two of three candidate models were
  unusable (`DCS_sanskrit_bert` turned out **degenerate** — identical embeddings at every position,
  caught before wasting a training run; `sanskrit-bert-pos` wouldn't load as an encoder at all).
  `tanuj437/SanskritBERT` worked after fixing a real bug (Devanagari-only vocabulary; this project's
  usual IAST text silently reproduced the same degenerate signature until transliterated first).
  Result: the real channel **beats its own shuffled control** on all three splits (so it does carry
  genuine signal) but **makes UFAL LAS worse than no channel at all** (0.4575 → 0.4372) — net
  negative, at only 3 training epochs (vs. the release's 10, an explicit resource-scoping decision,
  not a final verdict) and with an unquantifiable leak ceiling (the model's own pretraining corpus is
  undocumented). **No-go at this scale/budget**, not a closed question at a larger one.

## Honest summary

Every method that was supposed to close the Jev-vs-neural-parser gap — reflex, two Ollama model
sizes, reasoning mode, a BERT feature channel — either didn't help or made things worse, at the
scale and budget each was tried at. The neural parser remains the strongest available option, on
every register tested, including the epic-adjacent one (UFAL). It is also the option with the least
resolved fit to the target domain: no genuinely epic-register gold exists to validate against, only
UFAL as a proxy, and the BERT-channel attempt suggests closing that gap is not trivial.

## Not decided here — options for the next step

1. **Use the neural parser as-is to silver-annotate the epics**, accepting UFAL-proxy-measured
   quality (UAS ~0.73, LAS ~0.60) as the honest expectation, not Vedic's higher numbers.
2. **Retry the BERT channel at full scale** (10 epochs, a bigger/better Sanskrit-pretrained model if
   one can be found or trained) before concluding it doesn't work — the 3-epoch result beat its
   shuffled control, which is a real if small signal, not nothing.
3. **Use Jev anyway**, on the reasoning that any structure over currently-zero structure has value
   for an exploratory pass, explicitly labelled lower-confidence than the neural parser's output —
   this was the original design intent and hasn't been ruled out, only shown to underperform the
   alternative.
4. **Some ensemble** — e.g. neural parser as the primary annotation, Jev (or the exposed confidence
   scores from Task 1) flagging low-confidence edges for hand review, closer to the "bootstrap plus
   verification" design this plan explicitly moved away from earlier, but now with real numbers
   behind the tradeoff rather than an assumption.

Whichever is chosen, the translation-alignment table (canto-level only) and the raw-text annotation
driver are ready to use as-is.
