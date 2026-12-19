#!/bin/bash
# Biaffine decoder on the 0.3.6 student encoder: {gold-sentence (P) | whole-document (D)} x {hidden 96 | 256}, 3 seeds.
# Epoch chosen on DEV; test reported at that epoch. Usage: run_lzh_arcf_grid.sh [PARALLEL=4]
cd "$(dirname "$0")/.."
PY=.venv/bin/python
run() {  # ARM SEED
  arm=$1; s=$2
  case $arm in
    P96)  extra="--presegment --batch 32 --hidden 96" ;;
    P256) extra="--presegment --batch 32 --hidden 256" ;;
    D96)  extra="--batch 4 --hidden 96" ;;
    D256) extra="--batch 4 --hidden 256" ;;
  esac
  $PY -u scripts/train_arcfactored.py --lang lzh_siku --joint-label --dev-select --dropout 0.2 --decay 0.95 \
      --epochs 10 --seed $s $extra --save training_lzh_arcf_${arm}_s$s > train_lzh_arcf_${arm}_s$s.log 2>&1
}
export -f run; export PY
for s in 0 1 2; do for arm in D96 D256 P96 P256; do echo "$arm $s"; done; done | xargs -P ${1:-4} -L 1 bash -c 'run $0 $1'
