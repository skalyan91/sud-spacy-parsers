#!/bin/bash
# parser + joint reading model retrained on the tags of tagger.py (fold nets for train, NET for the rest). Needs tf{0..4}.pt and tag.pkl
set -uo pipefail
cd "$(dirname "$0")/../.."; C=scripts/sa_joint; R=${1:?working directory}; NET=${2:?net}; J=$R/joint; PY=.venv/bin/python
export VECLIB_MAXIMUM_THREADS=3 OMP_NUM_THREADS=3
die() { echo "FAILED: $*"; exit 1; }
$PY -u $C/foldtag.py $J $NET $J/nt || die foldtag
ARC="--lang sa --joint --bilstm --presegment --joint-label --agreement --direction --pos --lemvec --feat --batch 32 --dropout 0.2 --decay 0.95 --epochs 10 --dev-select --join 0.5 --join-sizes 2,3,4,5 --marks --tags $J/nt.tags.pkl"
P=(); for s in 0 1 2; do $PY -u scripts/train_arcfactored.py $ARC --seed $s --save training_sa_arcfactored_rl4t_s$s > train_sa_arcfactored_rl4t_s$s.log 2>&1 & P+=($!); done
for p in "${P[@]}"; do wait $p || die "arc $p"; done; echo ARCDONE
P=(); for s in 0 1 2; do $PY -u $C/fit.py $R ntj 3 $s training_sa_arcfactored_rl4t_s0 70 > $J/fit_ntj_s$s.log 2>&1 & P+=($!); done
for p in "${P[@]}"; do wait $p || die "fit $p"; done; echo FITDONE
N=corpus_sa_mwt_rl4_norm/train.csl_mwt.spacy; B=training_sa_mp2_sub_s1/model-best
for s in 0 1 2; do
  $PY $C/export.py $J/jn_ntj_T3_s$s.pt $B training_sa_arcfactored_rl4t_s$s models/sa_joint/rl4tev_s$s.npz --unary 0.5 --scale 0.6 --evidence $N --readings $NET || die export
  $PY scripts/seal_sa_arcfactored.py --checkpoint training_sa_arcfactored_rl4t_s$s --base $B --root-penalty 1.0 --out training_sa_rl4t_nojoint_s${s}_graft || die seal
done
P=(); for s in 0 1 2; do $PY $C/eval6.py dev 0,1,2 training_sa_rl4m_ev_s${s}_graft training_sa_rl4m_ev_s${s}_graft@$NET training_sa_rl4t_nojoint_s${s}_graft+models/sa_joint/rl4tev_s$s.npz@$NET > $J/e6_$s.txt 2>&1 & P+=($!); done
for p in "${P[@]}"; do wait $p || die "eval $p"; done; echo CHAINDONE
