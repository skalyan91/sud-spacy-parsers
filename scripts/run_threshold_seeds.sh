#!/bin/bash
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python3

wait_for() {
  for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 30; done
  done
}

for variant in t60 t70; do
  echo "=== launching $variant batch: $(date) ==="
  pids=()
  for seed in 0 1 2; do
    rm -rf "training_lzh_crossunit_refined_${variant}_s${seed}"
    nohup $PY -u -m spacy train configs/config_lzh_crossunit_exp.cfg \
      --code scripts/seg_code.py \
      --output "training_lzh_crossunit_refined_${variant}_s${seed}" \
      --paths.train "corpus_lzh_crossunit_exp/lzh_crossunit_variant_refined_${variant}_train.spacy" \
      --paths.dev "corpus_lzh_crossunit_exp/lzh_crossunit_variant_refined_${variant}_dev.spacy" \
      --system.seed ${seed} \
      > "/tmp/train_refined_${variant}_s${seed}.log" 2>&1 &
    pids+=($!)
    echo "  $variant seed $seed PID $!"
  done
  wait_for "${pids[@]}"
  echo "=== $variant batch done: $(date) ==="
done

echo "ALL_THRESHOLD_RUNS_DONE: $(date)" > /tmp/crossunit_threshold_done.marker
echo "ALL_THRESHOLD_RUNS_DONE"
