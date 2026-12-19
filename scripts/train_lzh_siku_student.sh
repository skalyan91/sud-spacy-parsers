#!/usr/bin/env bash
# lzh base arm (tok2vec + parser + tagger) on a FROZEN distilled-SikuBERT student + learned layer mix + the
# base arm's hash-embed CNN -- the recipe that won for English (en_sud_ewt_gum 0.3.0). Compared against
# training_lzh_seg (LAS 76.46 gold-preproc, metrics/lzh/metrics_lzh_seg_gp.json).
#   bash scripts/train_lzh_siku_student.sh TAG [SEED]   (reads configs/config_lzh_siku_student.cfg; TAG names the output)
# The student's training corpus contains 14 % of dev and 24 % of test sentences verbatim (user's decision to
# keep them: intertextuality), so scores here are UPPER BOUNDS on unseen text.
set -uo pipefail
cd "$(dirname "$0")/.."
TAG=${1:?tag}; SEED=${2:-0}
PY=.venv/bin/python
CFG=${CFG:-configs/config_lzh_siku_student.cfg}
OUT=training_lzh_siku_${TAG}_s$SEED
C=corpus_lzh_trad/lzh_kyoto-sud
S=relabeled_ext.udep_ruled.punct.rulemerged.spacy
mkdir -p metrics/lzh
PYTHONUNBUFFERED=1 $PY -u -m spacy train $CFG --code scripts/lzh_siku_code.py \
  --output $OUT/ --system.seed $SEED --paths.train $C-train.$S --paths.dev $C-dev.$S \
  > train_lzh_siku_${TAG}_s$SEED.log 2>&1
$PY -m spacy evaluate $OUT/model-best $C-test.$S --gold-preproc --code scripts/lzh_siku_code.py \
  --output metrics/lzh/metrics_lzh_siku_${TAG}_s${SEED}_gp.json > eval_lzh_siku_${TAG}_s$SEED.log 2>&1
echo DONE $TAG $SEED
