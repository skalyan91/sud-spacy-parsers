#!/bin/bash
# Pause-period fix: {transition parser | whole-doc decoder (hidden 96)} x seeds 0-2 on corpus_lzh_trad_pf.
# Usage: run_lzh_pf.sh [PARALLEL=3]. Outputs training_lzh_pf_{trans,dec}_s$S, train_lzh_pf_*_s$S.log
cd "$(dirname "$0")/.."
PY=.venv/bin/python; PF=corpus_lzh_trad_pf/lzh_kyoto-sud-%s.relabeled_ext.udep_ruled.punct.rulemerged.spacy
run() {  # KIND SEED
  k=$1; s=$2
  if [ $k = trans ]; then
    $PY -m spacy train configs/config_lzh_siku_final_h256.cfg --output training_lzh_pf_trans_s$s --code scripts/lzh_siku_code.py \
      --paths.train ${PF/\%s/train} --paths.dev ${PF/\%s/dev} --system.seed $s > train_lzh_pf_trans_s$s.log 2>&1
  else
    $PY -u scripts/train_arcfactored.py --lang lzh_siku_pf --joint-label --dev-select --dropout 0.2 --decay 0.95 \
      --epochs 10 --seed $s --batch 4 --hidden 96 --save training_lzh_pf_dec_s$s > train_lzh_pf_dec_s$s.log 2>&1
  fi
}
export -f run; export PY PF
for s in 0 1 2; do for k in trans dec; do echo "$k $s"; done; done | xargs -P ${1:-3} -L 1 bash -c 'run $0 $1'
