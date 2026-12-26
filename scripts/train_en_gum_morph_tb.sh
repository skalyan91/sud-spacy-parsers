#!/usr/bin/env bash
# en_gum morphologiser on the parser's frozen TinyBERT+hash tok2vec (listener) against the released recipe (own
# 64-wide HashEmbedCNN), three seeds each, on the dist7 base and the vnrulings7 corpus.
#     bash scripts/train_en_gum_morph_tb.sh [SEEDS...]      # default 0 1 2; writes training_en_gum_morph{,_tb}_dist7_s<seed>
# Arms run concurrently, THREADS torch/BLAS threads each.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
C=corpus_en_gum_vnrulings7/en_ewtgum-sud
TR=$C-train.relabeled_ext.udep_resolved.agreefix.spacy; DV=$C-dev.relabeled_ext.udep_resolved.agreefix.spacy
SEEDS=${*:-0 1 2}; THREADS=${THREADS:-2}; EXTRA=${EXTRA:-}
run() {  # $1=arm suffix ("" or _tb)  $2=seed
  out=training_en_gum_morph$1_dist7_s$2
  OMP_NUM_THREADS=$THREADS VECLIB_MAXIMUM_THREADS=$THREADS PYTHONUNBUFFERED=1 \
    $PY -u -m spacy train configs/config_en_gum_morph$1_dist7.cfg --code scripts/seg_code.py --output $out/ \
    --paths.train "$TR" --paths.dev "$DV" --system.seed $2 $EXTRA > train_en_gum_morph$1_dist7_s$2.log 2>&1
  echo "$out exit $?"
}
for s in $SEEDS; do run "" $s & run _tb $s & done
wait
echo MORPH_DONE
