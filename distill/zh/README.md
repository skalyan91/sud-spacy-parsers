# zh teacher-to-student parser distillation (prepared, NOT run)

Protocol, decision rule and scripts are those of the lzh run (`scripts/run_lzh_distill.sh`). Nothing here has used a GPU,
a pod or the network. Fixed in advance: distilled mean test LAS minus baseline mean >= +1.0 **and** every distilled seed
above every baseline seed = real gain. Anything else is reported as "no gain".

## 1. The corpus the experiment must use

The shipped `zh_sud_gsd` 0.3.0 parser is `training_zh_bert_t2s_h256_full_s0/model-best` (its `config.cfg` names the files):

| split | path (read-only, exists) | tokens |
|---|---|---|
| train | `corpus_zh_trad/zh_gsd-sud-train.relabeled_ext.spacy` | 98 614 |
| dev | `corpus_zh_trad/zh_gsd-sud-dev.relabeled_ext.spacy` | 12 665 |
| test | `corpus_zh_trad/zh_gsd-sud-test.relabeled_ext.spacy` | 12 010 |

Verified token for token against `assets_zh/SUD_Chinese-GSD/zh_gsd-sud-{train,dev,test}.relabeled_ext.conllu`: identical
text, identical DEPREL (apart from the `ROOT`/`root` spelling), identical heads. Traditional script, `relabeled_ext` (LLM
comp:obl/mod pass, 28 Jun / 14 Jul), conformance fixes included (`conj:appos`, `conj:dicto`).

**Is there a newer chain?** Looked for the English trap (rulings applied after the arm was built). English's chain
(`relabel_vnrulings.py`, `resolve_udep.py`, `fix_verb_agreement.py`) is English-only. The only later rule-based pass that
touches zh is `apply_udep_rules.py` (3 Aug), and it exists only for **GSDSimp** (zh is skipped in
`retrain_udep_ruled.sh`: "<= 0.05 %, too few tokens"). `distill/zh/build_zh_ruled_corpus.py` re-derives it on the
TRADITIONAL train split (15 rules, no LLM, nothing under `assets_zh/` touched) into
`distill/zh/corpus_zh_trad_udepruled/` (conllu + .spacy, new directory):

| split | DEPREL changes | % of tokens | head changes |
|---|---|---|---|
| train | 46 | 0.047 | 0 |
| dev | 3 | 0.024 | 0 |
| test | 5 | 0.042 | 0 |

**Decision: use the shipped corpus.** The ruled chain is a rewrite of 54 `udep` tokens, below anything the metric can
see, and it would break comparison with the shipped arm's own files. No LLM pass is missing. (If you want the ruled corpus
anyway: pass `--paths.train/--paths.dev` and the test path in the run script; it is a drop-in.)

## 2. Student and teacher

Student = the shipped arm exactly: `configs/config_zh_bert_t2s_h256.cfg` (frozen `models/minirbt_h288`, 6L-288D, learned
layer mix, hash CNN 96, `models/t2s_charmap.json` simplified-character map, `TransitionBasedParser.v2` hidden width 256,
listener width 288+96 = 384). `distill/zh/config_zh_student.cfg` is that file with train/dev filled in and ONE change:
`[nlp.tokenizer]` is the char segmenter and `[initialize.tokenizer]` is empty, because the shipped training config points
at pkuseg files (`models/zh_gsdsimp_pkuseg`, `corpus_zh_pkuseg_simp/userdict.txt`) that a pod will not have and that
nothing reads (gold words in, gold words scored). `spacy debug config` passes; a 30-step CPU smoke train on a mixed
gold+labelled-silver directory, then `score_bare_lzh.py`, ran end to end.

Teacher = same recipe, encoder swapped (`make_zh_teacher_config.py`):

| id | arch | licence | vocab |
|---|---|---|---|
| `hfl/chinese-roberta-wwm-ext` (default, `--encoder base`) | BertModel 12L-768D | Apache-2.0 (HF card metadata; repo ymcui/Chinese-BERT-wwm also Apache-2.0) | 21 128, config.json read from the Hub |
| `hfl/chinese-roberta-wwm-ext-large` (`--encoder large`) | BertModel 24L-1024D | Apache-2.0 (HF card metadata) | 21 128 |

Both are BERT architecture, so `sud.TinyBertPlusHash.v1` loads them via `model_path`; both share minirbt's 21 128-piece vocab,
so the char map (`3 751` chars, applied before word-piece lookup) still feeds the encoder simplified forms, as it did for the
student (+1.7 LAS over traditional input). The hfl README says the wiki+ext corpus "includes simplified and traditional"
and totals 5.4B words; it does not say what proportion, nor give the news/QA sources (**not verifiable, record as such**).
Listener widths become 864 (base) / 1120 (large). Fine-tune mode as lzh: warmup_linear 1000/20000, lr 1e-4.
Generated: `config_zh_teacher_ft.cfg` (base), `config_zh_teacher_large_ft.cfg`, `config_zh_teacher_frozen.cfg`.
`spacy debug config` on the teacher fails ONLY at `BertConfig.from_pretrained("models/chinese_roberta_wwm_ext")` (weights absent), after
the config validated. Weights were not downloaded.

Headroom gate (measure BEFORE any silver work): the shipped student, scored with `score_bare_lzh.py` (the harness
every number below uses), reads **dev LAS 72.27 / test LAS 73.02** (UAS 76.52 / 76.85, SENTS_F 98.8 / 99.1). Teacher must read
**dev LAS >= 75.3** (+3) under the same script. Try base first; only if it fails the gate, try large.

## 3. Silver text

Local, traditional, monolingual: only `assets_bible/cuv_*.wiki` (5 books, Chinese Union Version from Wikisource, ~0.7 MB, ~5 000
sentences after cleaning). Text is public domain (1919), the Wikisource wrapper CC BY-SA. It is the wrong register (old
punctuation 、 ． , pause/final ratio p5-p95 1.9-3.8 against gold 1.0-2.9) and 40x too small: use it only as a smoke test.
`assets_cbdb` is a names database, `assets_generic*` zh files are the GSD sentences again (all excluded by the leak filter anyway).

Must be downloaded (not done): **zh Wikipedia**, `https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2`
(about 3 GB; CC BY-SA 4.0 + GFDL; text is a mixture of scripts and variants, so `build_zh_silver.py` converts per paragraph with
OpenCC `s2tw`, only where `zh_script._looks_simplified` says simplified; a blanket `s2tw` would turn 皇后 into 皇後).
Extract: `python -m wikiextractor.WikiExtractor --no-templates -o zhwiki_txt --processes 4 -b 100M zhwiki-latest-pages-articles.xml.bz2`
(WikiExtractor is GPL-3.0; it is a build tool, not shipped). Alternative CC-100 `zh-Hant` is under the Common Crawl terms of use,
which I could not confirm as a redistribution licence: avoid for anything that ships.
GSD's own source is web text, so Wikipedia is a domain neighbour, not a match.

### Tokeniser, loaded standalone
The released tokeniser is `sud.ZhTradTokenizer.v1` (char tagger `model.bin`, traditional jieba dictionary, lexicon). It loads with
`seg_code` imported and every component excluded, from any packaged zh directory (segmenter `model.bin` hashes identically in
`build_sud/work_zh` and the 0.3.0 build):

    spacy.load("build_sud/zh/zh_sud_gsd-0.3.0/zh_sud_gsd/zh_sud_gsd-0.3.0", exclude=["tok2vec","parser","tok2vec_tag","morphologizer","lemmatizer","tagger"])

(`build_sud/work_zh` also works but its `meta.json` still says 0.2.0.) Needs `jieba` and `opencc`.

### Measured gold punctuation profile (relabeled_ext, GSD traditional)
- Pause marks (， 、 ； ：) per final mark (。 ！ ？): train **1.87** (3 997 sentences), dev 1.99, test 1.84. Over 10-sentence windows:
  train p5/p25/p50/p75/p95 = 1.0 / 1.44 / 1.8 / 2.2 / 2.9. Filter default 1.0 to 3.0.
- 99.3 % of sentences end in 。 (or a closer after it); mid-sentence finals are rare (25 in 3 997).
- Sentence length in characters: mean 39, median 34, p5 16, p95 79 (24.7 words). Filter 8 to 100 letters.
- Full-width punctuation throughout; ASCII digits and Latin letters in **41 %** of sentences, so (unlike lzh) they are allowed, capped at 30 % of a sentence.
- Quotes 「」 in 7 % of sentences.

### Defect found while testing the tokeniser (hazard 11 territory)
On 10-sentence concatenated text the released tokeniser glues a sentence-initial 。 to the next word (`。他`) in about 70 % of
windows; gold never does. On gold-test windows token F is 91.24 as released and 91.68 with leading marks split off. `build_zh_silver.py`
repairs this (peels leading boundary marks) and drops any doc still fusing one. This is also part of why the wheel's raw tokenisation F
(91.96) sits at ~92. It is not fixed in the wheel and is outside this experiment, but it is a cheap lead.

### Tests run (scratchpad, not committed)
- Gold-derived text (GSD test, 10 sentences per line): 306 of 327 sentences removed as sharing a 10-letter shingle with gold,
  the other 21 removed as ASCII-heavy or length; **0 docs out**. The leak filter fires.
- Bible text: 5 152 sentences, 54 length, 39 duplicates, 174 windows dropped by the profile filter, 282 docs / 58 019 tokens out; teacher_label_lzh.py
  parsed them with the shipped student (2 849 sentences found for ~2 820 expected).

    .venv/bin/python distill/zh/build_zh_silver.py --text 'zhwiki_txt/*/wiki_*' --out silver_zh/silver_words.spacy \
        --stats-out silver_zh/silver_stats.json --sentences 120000 --max-per-file 400

## 4. Scoring and labelling scripts

`scripts/score_bare_lzh.py` and `scripts/teacher_label_lzh.py` work **unchanged** for zh: they import `seg_code` and
`sud_tinybert_embed` (the encoder architecture and `sud.GoldTokCorpus.v1`), build docs from gold words, and run
`[tok2vec, tagger, parser]`. Checked by running both on the existing arm. The tokenizer never runs, so the char
segmenter in the pod config is harmless. `run_zh_distill.sh` calls them directly.

## 5. Commands in order

Local (Mac, `.venv`):

    # 0. silver (needs the downloaded dump; section 3)
    .venv/bin/python distill/zh/build_zh_silver.py --text 'zhwiki_txt/*/wiki_*' --out silver_zh/silver_words.spacy --stats-out silver_zh/silver_stats.json
    # configs already generated; to regenerate:
    .venv/bin/python distill/zh/make_zh_teacher_config.py ft distill/zh/config_zh_teacher_ft.cfg

Pod (one A40, $0.59/h; venv at /workspace/venv, repo at /workspace/sud; needs `scripts/`, `distill/zh/`, `corpus_zh_trad/*relabeled_ext.spacy`,
`models/minirbt_h288`, `models/t2s_charmap.json`, `silver_zh/silver_words.spacy`):

    huggingface-cli download hfl/chinese-roberta-wwm-ext --local-dir models/chinese_roberta_wwm_ext      # ~400 MB; large: ~1.3 GB
    # 1. teacher, ~20k steps
    python -u -m spacy train distill/zh/config_zh_teacher_ft.cfg --output /workspace/teacher_zh --code scripts/lzh_siku_code.py --gpu-id 0
    # 2. HEADROOM GATE
    python scripts/score_bare_lzh.py /workspace/teacher_zh/model-best corpus_zh_trad/zh_gsd-sud-dev.relabeled_ext.spacy corpus_zh_trad/zh_gsd-sud-test.relabeled_ext.spacy
    #    stop here unless dev LAS >= 75.3 (student 72.27)
    # 3. label silver, train six students, score them
    bash distill/zh/run_zh_distill.sh
    # 4. read the scores
    grep -H dep_las logs/*.score

Cost (estimates; no timing from the lzh run is recorded in the repo): teacher ~1 h (~$0.6-1 base; large ~2.5x), labelling 120 000 sentences (about 3 M
tokens) 0.5-1 h, six frozen-encoder students at 4 concurrent about 3-5 h, so **about $4-8 total with the base teacher** (roughly $6-11 with large).

## 6. Licences / NOTICE

- Teacher `hfl/chinese-roberta-wwm-ext` (or `-large`): Apache-2.0. It is not shipped, but its labels shape the student; record id, licence and the
  undocumented pre-training corpus in `NOTICE/` beside the minirbt entry.
- Silver text, zh Wikipedia: CC BY-SA 4.0 (+ GFDL). The wheel is already CC BY-SA 4.0; add attribution to the dump and the date.
- OpenCC (Apache-2.0) and the jieba dictionary are already in the wheel's notices.

## 7. Risks specific to zh

1. **Release figure is not comparable.** `score_bare_lzh.py` reads the shipped arm at test LAS 73.02; the release table says 70.76 (`spacy evaluate --gold-preproc`). Same
   model, different harness. Compare distilled vs base arms from this experiment only; never quote against 70.76.
2. **Silver tokens are noisy, scoring tokens are gold (hazard 11).** The tokeniser is ~92 F, so the teacher labels ~8 % wrong words; scoring on gold tokens
   cannot see a student that learned from them. Any win must be confirmed raw end-to-end on a rebuilt wheel (current raw LAS 65.71).
3. **Student width 256 and the frozen encoder.** Width 128 to 256 is already confounded with the encoder in the shipped figure; both arms here share 256, so it
   does not bias the comparison. A frozen 6L encoder may be the bottleneck, not data: if base and dist are equal, that is the reason to test.
4. **Domain.** GSD is web/news-like; Wikipedia is encyclopaedic. Teacher agreement can be high on text the student never meets.
5. **Config tokenizer change** is the only deviation from the shipped training config; baseline seeds here are retrained under it, so it cancels, but a
   baseline mean far from 73.0 test (about 72-73.5 expected) would mean it matters.
6. **Packaging** (if it wins): `package_sud.sh zh` takes `ZH_BERT_ARM`; the order `[tok2vec, parser, tok2vec_tag, ...]` and the sealed char map (hazards 2, 4, 8)
   apply; a distilled arm must be hashed out of the built wheel.
7. Silver SENT_START comes from the teacher; check `silver_labelled` sentence count against `~sentences` (the Bible smoke test matched to 1 %).
8. `shuffle = false` in the zh reader (the lzh config had `true`); with `max_epochs = 0` spaCy reshuffles the list each epoch, so it should not matter, but the
   gold-only arm sees a 4 000-sentence corpus and the mix 120 000: the same step budget is then 40 000 steps over very different epoch counts.
