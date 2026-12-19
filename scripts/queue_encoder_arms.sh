#!/usr/bin/env bash
# Run the Korean and Chinese frozen-encoder arms one after another, once no other `spacy train` is running
# (the Mac has 12 cores and two arms already trained on it at the same time slow each other badly).
# Every arm has the parser's hidden layer at 256. Order = cheapest first (ko trains on 57k tokens).
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -f "spacy train" >/dev/null; do sleep 60; done
K=corpus_ko_eojeol/ko_gsd-sud; ZS=relabeled_ext
bash scripts/train_encoder_arm.sh ko_analyser_bert_h256 configs/config_ko_analyser_bert_h256.cfg ko $K relabeled_ext 0
bash scripts/train_encoder_arm.sh ko_eojeol_bert_h256   configs/config_ko_eojeol_bert_h256.cfg   ko $K relabeled_ext 0
bash scripts/train_encoder_arm.sh zh_bert_h256          configs/config_zh_bert_h256.cfg          zh corpus_zh_trad/zh_gsd-sud relabeled_ext 0
echo "QUEUE DONE $(date +%T)"
