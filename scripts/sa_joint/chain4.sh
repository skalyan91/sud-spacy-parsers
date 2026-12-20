#!/bin/bash
# labels with `iti` over the whole quotation (build_sa_iti_corpus.py): single-sentence arm and joined-sentence arm, three seeds each
set -uo pipefail
cd "$(dirname "$0")/../.."; C=scripts/sa_joint; R=${1:?working directory}; J=$R/joint; PY=.venv/bin/python
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2
die() { echo "FAILED: $*"; exit 1; }
ARC="--lang sa --joint --bilstm --presegment --joint-label --agreement --direction --pos --lemvec --feat --batch 32 --dropout 0.2 --decay 0.95 --epochs 10 --dev-select"
P=()
for s in 0 1 2; do for arm in "rl4" "rl4j --join 0.5"; do set -- $arm; n=$1; shift
  $PY -u scripts/train_arcfactored.py $ARC "$@" --seed $s --save training_sa_arcfactored_${n}_s$s > train_sa_arcfactored_${n}_s$s.log 2>&1 & P+=($!); done; done
for p in "${P[@]}"; do wait $p || die "arc $p"; done; echo ARCDONE
P=(); for s in 0 1 2; do $PY -u $C/fit.py $R jk4 3 $s training_sa_arcfactored_rl4_s0 > $J/fit_jk4_s$s.log 2>&1 & P+=($!); done
for p in "${P[@]}"; do wait $p || die "fit $p"; done
P=(); for s in 0 1 2; do $PY -u $C/fit.py $R jk4j 3 $s training_sa_arcfactored_rl4j_s0 70 > $J/fit_jk4j_s$s.log 2>&1 & P+=($!); done
for p in "${P[@]}"; do wait $p || die "fitj $p"; done; echo FITDONE
N=corpus_sa_mwt_rl4_norm/train.csl_mwt.spacy; B=training_sa_mp2_sub_s1/model-best
for s in 0 1 2; do for n in rl4 rl4j; do k=jk4; pen=0; [ $n = rl4j ] && k=jk4j && pen=1.5   # 1.5: best mean of single and joined dev LAS
  # unary, scale and evidence weight are those tuned on dev for the previous labels
  $PY $C/export.py $J/jn_${k}_T3_s$s.pt $B training_sa_arcfactored_${n}_s$s models/sa_joint/${n}ev_s$s.npz --unary 0.5 --scale 0.6 --evidence $N || die export
  $PY scripts/seal_sa_arcfactored.py --checkpoint training_sa_arcfactored_${n}_s$s --base $B --joint-reading models/sa_joint/${n}ev_s$s.npz --root-penalty $pen --out training_sa_${n}_ev_s${s}_graft || die seal
done; done
echo CHAINDONE
