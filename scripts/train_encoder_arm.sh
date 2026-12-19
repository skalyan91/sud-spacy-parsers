#!/usr/bin/env bash
# Train one base-arm config (tok2vec + tagger + parser) that carries a FROZEN small pretrained encoder
# (sud.TinyBertPlusHash.v1), then score it on the test split with --gold-preproc, as the baselines were.
#   bash scripts/train_encoder_arm.sh NAME CONFIG LANGDIR CORPUS_PREFIX SUFFIX [SEED]
#     NAME          output stem: training_NAME_sSEED/, train_NAME_sSEED.log, metrics/LANGDIR/metrics_NAME_sSEED_gp.json
#     CORPUS_PREFIX e.g. corpus_ko_eojeol/ko_gsd-sud   (reads -train/-dev/-test + .SUFFIX.spacy)
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=${1:?}; CFG=${2:?}; LD=${3:?}; P=${4:?}; SUF=${5:?}; SEED=${6:-0}
PY=.venv/bin/python
CODE=scripts/lzh_siku_code.py            # seg_code (reader, custom languages) + the encoder architectures
export MECAB_PATH="${MECAB_PATH:-/opt/homebrew/lib/libmecab.dylib}"   # ko_analyser; harmless elsewhere
OUT=training_${NAME}_s$SEED
mkdir -p metrics/$LD
PYTHONUNBUFFERED=1 $PY -u -m spacy train $CFG --code $CODE --output $OUT/ --system.seed $SEED \
  --paths.train $P-train.$SUF.spacy --paths.dev $P-dev.$SUF.spacy > train_${NAME}_s$SEED.log 2>&1
$PY -m spacy evaluate $OUT/model-best $P-test.$SUF.spacy --gold-preproc --code $CODE \
  --output metrics/$LD/metrics_${NAME}_s${SEED}_gp.json > eval_${NAME}_s$SEED.log 2>&1
echo "DONE $NAME s$SEED $(date +%T)"
