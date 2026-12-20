#!/bin/bash
# sa on the final labels: baselines, then the jackknifed joint model
set -uo pipefail
cd "$(dirname "$0")/../.."; C=scripts/sa_joint
R=${1:?working directory}; J=$R/joint; PY=.venv/bin/python; N=corpus_sa_mwt_rl3_norm; M=$R/mp3; mkdir -p $M
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2
die() { echo "FAILED: $*"; echo CHAINDONE; exit 1; }
ARC="--lang sa --joint --bilstm --presegment --joint-label --agreement --direction --pos --lemvec --feat --batch 32 --dropout 0.2 --decay 0.95 --epochs 10 --dev-select"
all() { for p in "$@"; do wait $p || die "pid $p ($stage)"; done; }
stage=transition; P=()
for s in 0 1 2; do $PY -u -m spacy train configs/config_sa_morphparse2.cfg --output training_sa_mp2_rl3_s$s --code scripts/seg_code.py --system.seed $s --paths.train $N/train.csl_mwt.spacy --paths.dev $N/sa_vedic-sud-dev.csl_mwt.spacy > train_sa_mp2_rl3_s$s.log 2>&1 & P+=($!); done; all "${P[@]}"
for s in 0 1 2; do $PY $C/trans3.py training_sa_mp2_rl3_s$s/model-best | tail -3 || die score trans; done
scorers() { # ckpt prefix, scorer prefix
  P=(); for s in 0 1 2; do ( $PY scripts/train_morph_pair.py fit --lang sa --like $1_s$s --seed $s --out $2$s.npz && $PY scripts/train_morph_pair.py tune --lang sa --ckpt $1_s$s --scorer $2$s.npz --out $2${s}_tuned.npz ) > $2$s.log 2>&1 & P+=($!); done; all "${P[@]}"; }
stage=arc; P=()
for s in 0 1 2; do $PY -u scripts/train_arcfactored.py $ARC --seed $s --save training_sa_arcfactored_rl3_s$s > train_sa_arcfactored_rl3_s$s.log 2>&1 & P+=($!); done; all "${P[@]}"
stage=arc-scorer; scorers training_sa_arcfactored_rl3 $M/rl3_s
echo "== arc, not jackknifed"; $PY $C/dump2.py $R training_sa_arcfactored_rl3 rl3_ $M/rl3_s || die dump rl3
echo BASELINESDONE
until grep -q ALLDONE $J/jk.out; do sleep 20; done
$PY $C/jkdump.py $R || die jkdump
stage=arc-jk; P=()
for s in 0 1 2; do $PY -u scripts/train_arcfactored.py $ARC --seed $s --jackknife $J --save training_sa_arcfactored_rl3jk_s$s > train_sa_arcfactored_rl3jk_s$s.log 2>&1 & P+=($!); done; all "${P[@]}"
stage=jk-scorer; scorers training_sa_arcfactored_rl3jk $M/jk_s
echo "== arc, jackknifed"; $PY $C/dump2.py $R training_sa_arcfactored_rl3jk rl3jk_ $M/jk_s || die dump jk
stage=joint; P=(); for s in 0 1 2; do $PY -u $C/fit.py $R jktrain 3 $s > $J/fit_rl3_s$s.log 2>&1 & P+=($!); done; all "${P[@]}"
for s in 0 1 2; do for b in rl3_ rl3jk_; do $PY $C/score.py $R jn_jktrain_T3_s$s $b 3 || die score; done; done
echo CHAINDONE
