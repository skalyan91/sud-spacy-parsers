#!/usr/bin/env bash
# Teacher-to-student parser distillation for zh, on a GPU pod (venv at /workspace/venv, repo at /workspace/sud).
# NOT RUN. Modelled on scripts/run_lzh_distill.sh; see distill/zh/README.md for the steps before it.
#   1. the fine-tuned RoBERTa-wwm-ext teacher parses the clean silver words   (scripts/teacher_label_lzh.py, generic)
#   2. six students, same recipe: gold only (base) vs gold + silver (dist), seeds 0-2
#   3. each is scored on dev and test with gold tokens, whole docs            (scripts/score_bare_lzh.py, generic)
# Same step budget and patience for both arms, so the only difference is the training data.
# THREADS: single-threaded BLAS and four concurrent students (lzh: 123 threads per student on a 7.65-CPU pod gave
# 15 steps/min and two CUDA OOMs). The zh student's encoder is FROZEN minirbt, so each fits easily beside the others.
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
. /workspace/venv/bin/activate
cd /workspace/sud
TEACHER=${TEACHER:-/workspace/teacher_zh/model-best}   # output of the teacher run (step 3 of the README)
G=corpus_zh_trad/zh_gsd-sud                            # the corpus the shipped 0.3.0 arm trained on (README, section 1)
SFX=relabeled_ext.spacy
CFG=distill/zh/config_zh_student.cfg                   # shipped config, pod-safe tokenizer only
mkdir -p logs out corpus_mix silver_zh
for f in $G-train.$SFX $G-dev.$SFX $G-test.$SFX $CFG silver_zh/silver_words.spacy models/minirbt_h288/config.json models/t2s_charmap.json; do
  [ -s "$f" ] || { echo "MISSING $f"; exit 1; }
done
if [ ! -s silver_zh/silver_labelled.spacy ]; then
  python -u scripts/teacher_label_lzh.py --model "$TEACHER" --in silver_zh/silver_words.spacy \
      --out silver_zh/silver_labelled.spacy --gpu > logs/label.log 2>&1 || { echo LABEL_FAILED; exit 1; }
fi
cp $G-train.$SFX corpus_mix/gold_train.spacy
cp silver_zh/silver_labelled.spacy corpus_mix/silver_labelled.spacy
run() {  # arm seed
  arm=$1; s=$2
  if [ "$arm" = base ]; then TR=$G-train.$SFX; else TR=corpus_mix; fi
  rm -rf out/${arm}_s$s
  python -u -m spacy train $CFG --output out/${arm}_s$s --code scripts/lzh_siku_code.py \
      --paths.train $TR --paths.dev $G-dev.$SFX --system.seed $s --training.max_steps 40000 --training.patience 8000 \
      --gpu-id 0 > logs/${arm}_s$s.log 2>&1
  python -u scripts/score_bare_lzh.py out/${arm}_s$s/model-best $G-dev.$SFX $G-test.$SFX > logs/${arm}_s$s.score 2>&1
  echo "DONE ${arm}_s$s"
}
export -f run; export G SFX CFG
# RUNS="base 2;dist 2" PAR=2 bash distill/zh/run_zh_distill.sh starts a subset
printf '%s\n' "${RUNS:-base 0;dist 0;base 1;dist 1;base 2;dist 2}" | tr ';' '\n' | xargs -P ${PAR:-4} -L 1 bash -c 'run $0 $1'
echo ALL_DONE
