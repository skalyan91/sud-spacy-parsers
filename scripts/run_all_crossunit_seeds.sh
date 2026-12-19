#!/bin/bash
# Orchestrates all 12 (variant x seed) training runs sequentially by variant (3-way parallel
# within each variant, batches run one variant at a time to bound resource contention on a
# shared machine, per coordinator's explicit guidance). Waits for the already-running baseline
# batch first, then launches blind, classifier, direction in turn.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python3

wait_for() {
  for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 30; done
  done
}

echo "=== waiting for baseline batch (already launched) ==="
wait_for 49435 49437 49439
echo "baseline batch done: $(date)"

for variant in blind classifier direction; do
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
      > "/tmp/train_${variant}_s${seed}.log" 2>&1 &
    pids+=($!)
    echo "  $variant seed $seed PID $!"
  done
  wait_for "${pids[@]}"
  echo "=== $variant batch done: $(date) ==="
done

echo "ALL_12_RUNS_DONE: $(date)" > /tmp/crossunit_all_seeds_done.marker
echo "ALL_12_RUNS_DONE"
