#!/bin/bash
# the parser reads the editorial marks (m) and the clause cues as well (mc); joined items of 2-5 sentences; three seeds each
set -uo pipefail
cd "$(dirname "$0")/../.."; C=scripts/sa_joint; R=${1:?working directory}; J=$R/joint; PY=.venv/bin/python
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2
die() { echo "FAILED: $*"; exit 1; }
ARC="--lang sa --joint --bilstm --presegment --joint-label --agreement --direction --pos --lemvec --feat --batch 32 --dropout 0.2 --decay 0.95 --epochs 10 --dev-select --join 0.5 --join-sizes 2,3,4,5 --marks"
P=()
for s in 0 1 2; do for arm in "rl4m" "rl4mc --cues"; do set -- $arm; n=$1; shift
  $PY -u scripts/train_arcfactored.py $ARC "$@" --seed $s --save training_sa_arcfactored_${n}_s$s > train_sa_arcfactored_${n}_s$s.log 2>&1 & P+=($!); done; done
for p in "${P[@]}"; do wait $p || die "arc $p"; done; echo ARCDONE
N=corpus_sa_mwt_rl4_norm/train.csl_mwt.spacy; B=training_sa_mp2_sub_s1/model-best
for s in 0 1 2; do for n in rl4m rl4mc; do      # the joint reading nets read morphology only: those of chain4.sh, same labels
  $PY $C/export.py $J/jn_jk4j_T3_s$s.pt $B training_sa_arcfactored_${n}_s$s models/sa_joint/${n}ev_s$s.npz --unary 0.5 --scale 0.6 --evidence $N || die export
  $PY scripts/seal_sa_arcfactored.py --checkpoint training_sa_arcfactored_${n}_s$s --base $B --joint-reading models/sa_joint/${n}ev_s$s.npz --out training_sa_${n}_ev_s${s}_graft --root-penalty 1.0 || die seal
done; done
echo CHAINDONE
