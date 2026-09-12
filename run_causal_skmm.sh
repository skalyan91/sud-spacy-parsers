#!/usr/bin/env bash
# Sequential queue for the skmm half of the incremental-encoder batch: la, lzh, id, zh, yue, ta, te.
# One job at a time even though skmm has 12 idle cores -- keeps each run's wall-clock reproducible
# and this box has no Homebrew, so PY points at the conda env (see docs/memory "skmm remote
# compute" -- no `wait -n` on this box's stock bash 3.2 either, hence the simple sequential queue
# rather than a concurrency-throttled one).
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniconda3/envs/sudspacy/bin/python}
CODE="--code scripts/seg_code.py"

run() {  # $1=label $2=log $3...=spacy train args
  local label=$1 log=$2; shift 2
  echo "===== $label starting $(date) ====="
  $PY -u -m spacy train $CODE "$@" > "$log" 2>&1
  local rc=$?
  echo "===== $label finished $(date), exit $rc ====="
}

run "la causal" train_la_lemvec_causal.log \
  configs/config_la_lemvec_causal.cfg --output training_la_lemvec_causal/ \
  --paths.train corpus_la_ext_macron/la_ittbproiel-sud-train.relabeled_ext.macron.spacy \
  --paths.dev corpus_la_ext_union/dev

run "lzh causal" train_lzh_seg_causal.log \
  configs/config_lzh_seg_causal.cfg --output training_lzh_seg_causal/ --system.seed 0

run "id causal" train_id_split_seg_causal.log \
  configs/config_id_split_seg_causal.cfg --output training_id_split_seg_causal/

run "zh causal" train_zh_seg_causal.log \
  configs/config_zh_seg_causal.cfg --output training_zh_trad_causal/ \
  --paths.train corpus_zh_trad/zh_gsd-sud-train.relabeled_ext.spacy \
  --paths.dev corpus_zh_trad/zh_gsd-sud-dev.relabeled_ext.spacy

run "yue causal" train_yue_seg_causal.log \
  configs/config_yue_seg_causal.cfg --output training_yue_seg_causal/ \
  --paths.train corpus_yue_ext/yue_hk-sud-train.relabeled_ext.spacy \
  --paths.dev corpus_yue_ext/yue_hk-sud-dev.relabeled_ext.spacy

run "ta causal" train_ta_both_seg_causal.log \
  configs/config_ta_seg_causal.cfg --output training_ta_both_seg_causal/ \
  --paths.train corpus_ta/ta_ttb_mwtt-sud-train.spacy \
  --paths.dev corpus_ta/ta_ttb_mwtt-sud-dev.spacy

run "te causal" train_te_seg_causal.log \
  configs/config_te_seg_causal.cfg --output training_te_seg_causal/ \
  --paths.train corpus_te/te_mtg-sud-train.spacy \
  --paths.dev corpus_te/te_mtg-sud-dev.spacy

echo "===== ALL SKMM CAUSAL RUNS DONE $(date) ====="
