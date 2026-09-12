#!/usr/bin/env bash
# Sequential queue for the "here" half of the incremental-encoder batch: ar, fa, ja causal arms,
# plus ko's baseline (seed 2; never trained locally before) and its causal counterpart. One job at
# a time -- this machine is also running other things, and CLAUDE.md's own operational notes say
# parallel CPU jobs on this box just contend rather than speeding anything up net.
set -uo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
export MECAB_PATH=${MECAB_PATH:-/opt/homebrew/lib/libmecab.dylib}
CODE="--code scripts/seg_code.py"

run() {  # $1=label $2=log $3...=spacy train args
  local label=$1 log=$2; shift 2
  echo "===== $label starting $(date) ====="
  $PY -u -m spacy train $CODE "$@" > "$log" 2>&1
  local rc=$?
  echo "===== $label finished $(date), exit $rc ====="
}

run "ar causal" train_ar_vocal_causal.log \
  configs/config_ar_vocal_causal.cfg --output training_ar_vocal_causal/ \
  --paths.train corpus_ar_vocal/ar_padt-sud-train.relabeled_ext.vocalised.spacy \
  --paths.dev corpus_ar_ext/ar_padt-sud-dev.relabeled_ext.spacy

run "fa causal" train_fa_vocal_causal.log \
  configs/config_fa_vocal_causal.cfg --output training_fa_vocal_causal/ \
  --paths.train corpus_fa_ext/fa_perdt-sud-train.relabeled_ext.spacy \
  --paths.dev corpus_fa_ext/fa_perdt-sud-dev.relabeled_ext.spacy

run "ja causal" train_ja_seg_causal.log \
  configs/config_ja_seg_causal.cfg --output training_ja_seg_causal/ \
  --paths.train corpus_ja_ext/ja_gsd-sud-train.relabeled_ext.spacy \
  --paths.dev corpus_ja_ext/ja_gsd-sud-dev.relabeled_ext.spacy

run "ko baseline (seed 2)" train_ko_analyser_s2.log \
  configs/config_ko_analyser.cfg --output training_ko_analyser_s2/ \
  --paths.train corpus_ko_eojeol/ko_gsd-sud-train.relabeled_ext.spacy \
  --paths.dev corpus_ko_eojeol/ko_gsd-sud-dev.relabeled_ext.spacy \
  --system.seed 2

run "ko causal (seed 2)" train_ko_analyser_causal_s2.log \
  configs/config_ko_analyser_causal.cfg --output training_ko_analyser_causal_s2/ \
  --paths.train corpus_ko_eojeol/ko_gsd-sud-train.relabeled_ext.spacy \
  --paths.dev corpus_ko_eojeol/ko_gsd-sud-dev.relabeled_ext.spacy \
  --system.seed 2

echo "===== ALL LOCAL CAUSAL RUNS DONE $(date) ====="
