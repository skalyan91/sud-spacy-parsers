#!/bin/bash
# Retrains all 6 non-baseline cross-unit variants (blind, classifier, direction, refined,
# refined_t60, refined_t70), 3 seeds each, on the run-splitting-bug-fixed corpora. baseline is
# NOT retrained -- it was never affected by the bug (--rules-only path was always correct) and its
# training_lzh_crossunit_baseline_s{0,1,2} checkpoints from the earlier round remain valid.
# One variant at a time (3-way parallel within a variant), matching this repo's own convention for
# bounding contention on a shared machine.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python3

wait_for() {
  for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 30; done
  done
}

for variant in blind classifier direction refined refined_t60 refined_t70; do
  echo "=== launching $variant batch: $(date) ==="
  pids=()
  for seed in 0 1 2; do
    rm -rf "training_lzh_crossunit_${variant}_s${seed}"
    nohup $PY -u -m spacy train configs/config_lzh_crossunit_exp.cfg \
      --code scripts/seg_code.py \
      --output "training_lzh_crossunit_${variant}_s${seed}" \
      --paths.train "corpus_lzh_crossunit_exp/lzh_crossunit_variant_${variant}_train.spacy" \
      --paths.dev "corpus_lzh_crossunit_exp/lzh_crossunit_variant_${variant}_dev.spacy" \
      --system.seed ${seed} \
      > "/tmp/train_corrected_${variant}_s${seed}.log" 2>&1 &
    pids+=($!)
    echo "  $variant seed $seed PID $!"
  done
  wait_for "${pids[@]}"
  echo "=== $variant batch done: $(date) ==="
done

echo "ALL_18_CORRECTED_RUNS_DONE: $(date)" > /tmp/crossunit_corrected_all_seeds_done.marker
echo "ALL_18_CORRECTED_RUNS_DONE"
