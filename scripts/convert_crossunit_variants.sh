#!/bin/bash
# Reconvert the six corrected corpus variants (blind, classifier, direction, refined, refined_t60,
# refined_t70) from their rebuilt .conllu (run-splitting bug fixed) to .spacy. baseline is untouched
# -- it was never affected by the bug, and its .spacy files are already current.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python3

for variant in blind classifier direction refined refined_t60 refined_t70; do
  for split in train dev test; do
    $PY -m spacy convert "gold/lzh_crossunit_variant_${variant}_${split}.conllu" \
      corpus_lzh_crossunit_exp/ --converter conllu -n 10
  done
  echo "=== converted $variant ==="
done
echo "CONVERT_DONE"
