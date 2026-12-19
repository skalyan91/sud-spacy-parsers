#!/usr/bin/env bash
# Teacher-to-student parser distillation for lzh, on a GPU pod (venv at /workspace/venv, repo at /workspace/sud).
#   1. the fine-tuned 12L SikuBERT teacher parses the clean silver words    (teacher_label_lzh.py)
#   2. six students, same recipe: gold only (base) vs gold + silver (dist), seeds 0-2
#   3. each is scored on the rewritten dev and test with gold tokens         (score_bare_lzh.py)
# Same step budget and patience for both arms, so the only difference is the training data.
# THREADS. The first launch left BLAS/torch at their defaults: 123 threads per student on a pod capped at 7.65 CPUs,
# 15 steps a minute each, and two CUDA OOMs from six students sharing 44 GB. Single-threaded BLAS and four
# concurrent students fixed both.
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
. /workspace/venv/bin/activate
cd /workspace/sud
G=corpus_lzh_trad_pf/lzh_kyoto-sud
SFX=relabeled_ext.udep_ruled.punct.rulemerged.spacy
mkdir -p logs out corpus_mix silver_lzh
if [ ! -s silver_lzh/silver_labelled.spacy ]; then
  python -u scripts/teacher_label_lzh.py --model /workspace/prev/model-best --in silver_lzh/silver_words.spacy \
      --out silver_lzh/silver_labelled.spacy --gpu > logs/label.log 2>&1 || { echo LABEL_FAILED; exit 1; }
fi
cp $G-train.$SFX corpus_mix/gold_train.spacy
cp silver_lzh/silver_labelled.spacy corpus_mix/silver_labelled.spacy
run() {  # arm seed
  arm=$1; s=$2
  if [ "$arm" = base ]; then TR=$G-train.$SFX; else TR=corpus_mix; fi
  rm -rf out/${arm}_s$s
  python -u -m spacy train configs/config_lzh_siku_final_h256.cfg --output out/${arm}_s$s --code scripts/lzh_siku_code.py \
      --paths.train $TR --paths.dev $G-dev.$SFX --system.seed $s --training.max_steps ${MAXSTEPS:-40000} --training.patience 8000 \
      --training.optimizer.learn_rate.total_steps ${TOTAL_STEPS:-20000} \
      --gpu-id 0 > logs/${arm}_s$s.log 2>&1
  python -u scripts/score_bare_lzh.py out/${arm}_s$s/model-best $G-dev.$SFX $G-test.$SFX > logs/${arm}_s$s.score 2>&1
  echo "DONE ${arm}_s$s"
}
# TOTAL_STEPS: the config's warmup_linear reaches 0 at step 20000, so the first run (max_steps 40000) learned nothing after that.
# The longer-schedule rerun used TOTAL_STEPS=40000 PAR=6 (six students fit one A40 with single-threaded BLAS).
export -f run; export G SFX
# RUNS="base 2;dist 2" PAR=2 bash scripts/run_lzh_distill.sh starts a subset (seeds 2 were started that way, beside seeds 0-1,
# once the thread fix showed six students fit in memory and CPU)
printf '%s\n' "${RUNS:-base 0;dist 0;base 1;dist 1;base 2;dist 2}" | tr ';' '\n' | xargs -P ${PAR:-4} -L 1 bash -c 'run $0 $1'
echo ALL_DONE
