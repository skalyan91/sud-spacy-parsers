#!/usr/bin/env bash
# Teacher-to-student parser distillation for en, on a GPU pod. DO NOT RUN FROM THE MAC; see distill/en/README.md.
# Repo at /workspace/sud, venv at /workspace/venv (python 3.12). Prerequisites are in the README (models/, silver/, corpus).
#   BASE_ONLY=1 PAR=3 bash distill/en/run_en_distill.sh   # the two-arm baseline only (no teacher needed): measure the student's dev LAS first
#   TEACHER=1 bash distill/en/run_en_distill.sh           # step 1: fine-tune the teacher, score it, print the headroom gate
#   bash distill/en/run_en_distill.sh                     # steps 2-4: label silver, six students (3 base + 3 dist), score, decide
#   RUNS="base 2;dist 2" PAR=2 bash ...                   # a subset
#   TEACHER_CFG=distill/en/config_en_teacher_large_ft.cfg TEACHER=1 ...   # the bert-large fallback
# Modelled on scripts/run_lzh_distill.sh.
# THREADS. Single-threaded BLAS/OpenMP: a pod capped at ~8 CPUs otherwise gets ~120 threads per process (lzh: 15 steps/min each, plus
# CUDA OOMs). SIX students fit one A40 this way (the longer lzh rerun ran six at once with PAR=6); the default here is PAR=6.
# TOTAL_STEPS. The student config's warmup_linear reaches EXACTLY 0 at its total_steps, so --training.max_steps alone (the first lzh
# run: max_steps 40000 against total_steps 20000) trains nothing past step 20000. Both are set from STEPS below, for BOTH arms.
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
. /workspace/venv/bin/activate
cd /workspace/sud
CODE=scripts/sud_tinybert_embed.py
G=corpus_en_gum_vnrulings7/en_ewtgum-sud
SFX=relabeled_ext.udep_resolved.agreefix.spacy
STUDENT_CFG=distill/en/config_en_student.cfg
TEACHER_CFG=${TEACHER_CFG:-distill/en/config_en_teacher_ft.cfg}
STEPS=${STEPS:-40000}; PATIENCE=${PATIENCE:-8000}
mkdir -p logs out corpus_mix silver

[ -f models/tinybert_general_4l_312d/pytorch_model.bin ] || { echo STUDENT_ENCODER_MISSING; exit 1; }
for f in $G-train.$SFX $G-dev.$SFX $G-test.$SFX; do [ -s $f ] || { echo MISSING $f; exit 1; }; done

# --- 1. teacher: fine-tuned bert-base-uncased (or bert-large with TEACHER_CFG), hash CNN kept
if [ "${TEACHER:-0}" = 1 ]; then
  grep -q 'models/bert_' $TEACHER_CFG && M=$(grep -o 'models/bert_[a-z_]*' $TEACHER_CFG | head -1) && { [ -f $M/config.json ] || { echo TEACHER_ENCODER_MISSING $M; exit 1; }; }
  rm -rf out/teacher
  python -u -m spacy train $TEACHER_CFG --output out/teacher --code $CODE \
      --paths.train $G-train.$SFX --paths.dev $G-dev.$SFX --system.seed 0 --gpu-id 0 > logs/teacher.log 2>&1
  python -u distill/en/score_en.py out/teacher/model-best $G-dev.$SFX $G-test.$SFX --json out/teacher.score.json > logs/teacher.score 2>&1
  cat logs/teacher.score
  echo "HEADROOM GATE: teacher dev gold-token LAS must be >= (base student dev LAS + 3.0). See README for the base figure. Stop if not."
  exit 0
fi

# --- 2. label the silver words (skipped when only the baseline is wanted)
if [ "${BASE_ONLY:-0}" != 1 ]; then
  if [ ! -s silver/silver_labelled.spacy ]; then
    python -u distill/en/teacher_label_en.py --model out/teacher/model-best --in silver/silver_words.spacy \
        --out silver/silver_labelled.spacy --gold-train $G-train.$SFX --gpu > logs/label.log 2>&1 || { echo LABEL_FAILED; exit 1; }
    cat logs/label.log | tail -4
  fi
  cp $G-train.$SFX corpus_mix/gold_train.spacy
  cp silver/silver_labelled.spacy corpus_mix/silver_labelled.spacy
fi

# --- 3/4. students + scoring. Same step budget, patience AND LR horizon for both arms.
run() {  # arm seed
  arm=$1; s=$2
  if [ "$arm" = base ]; then TR=$G-train.$SFX; else TR=corpus_mix; fi
  rm -rf out/${arm}_s$s
  python -u -m spacy train $STUDENT_CFG --output out/${arm}_s$s --code $CODE \
      --paths.train $TR --paths.dev $G-dev.$SFX --system.seed $s \
      --training.max_steps $STEPS --training.patience $PATIENCE \
      --training.optimizer.learn_rate.total_steps $STEPS --gpu-id 0 > logs/${arm}_s$s.log 2>&1
  python -u distill/en/score_en.py out/${arm}_s$s/model-best $G-dev.$SFX $G-test.$SFX --json out/${arm}_s$s.score.json > logs/${arm}_s$s.score 2>&1
  echo "DONE ${arm}_s$s"
}
export -f run; export G SFX STUDENT_CFG CODE STEPS PATIENCE
DEFAULT_RUNS="base 0;dist 0;base 1;dist 1;base 2;dist 2"
[ "${BASE_ONLY:-0}" = 1 ] && DEFAULT_RUNS="base 0;base 1;base 2"
printf '%s\n' "${RUNS:-$DEFAULT_RUNS}" | tr ';' '\n' | xargs -P ${PAR:-6} -L 1 bash -c 'run $0 $1'
python distill/en/decide.py out
echo ALL_DONE
