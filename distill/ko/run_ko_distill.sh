#!/usr/bin/env bash
# Teacher-to-student parser distillation for ko, on a GPU pod. DO NOT RUN FROM THE MAC; see distill/ko/README.md.
# Repo at /workspace/sud, venv at /workspace/venv (python 3.12). Prerequisites are in the README (mecab-ko, models/).
#   TEACHER=1 bash distill/ko/run_ko_distill.sh     # step 1 only: fine-tune the klue/bert-base teacher
#   bash distill/ko/run_ko_distill.sh               # steps 2-4: label silver, train 6 students, score
#   RUNS="base 2;dist 2" PAR=2 bash ...             # a subset
# Modelled on scripts/run_lzh_distill.sh. THREADS: single-threaded BLAS and four concurrent students per A40
# (lzh's fix for 123 threads per process on a CPU-capped pod). The ko analyser is python-per-token, so CPU
# count matters more than for lzh: the pod needs >= 8 vCPUs for four students.
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KO_ANALYSER_BACKEND=python-mecab-ko        # pin: natto-py is absent on the pod; say so rather than fall through
. /workspace/venv/bin/activate
cd /workspace/sud
CODE=scripts/lzh_siku_code.py                     # seg_code (GoldTokCorpus, sud.KoAnalyserEmbed.v1) + sud.TinyBertPlusHash.v1
P=corpus_ko_eojeol/ko_gsd-sud
SFX=relabeled_ext.spacy                           # the corpus the shipped 0.3.1 arm trained on (README section 1)
STUDENT_CFG=configs/config_ko_analyser_bert_h256.cfg
TEACHER_CFG=distill/ko/config_ko_teacher_ft.cfg
STEPS=${STEPS:-40000}; PATIENCE=${PATIENCE:-8000}
mkdir -p logs out corpus_mix silver_ko

# --- sanity: the analyser the pod will use, and the models directory
python - <<'PY' || { echo ANALYSER_MISSING; exit 1; }
import sys; sys.path.insert(0, "scripts")
import ko_analyser
print("analyser:", ko_analyser.backend_name(), ko_analyser.analyse("잡스는"))
PY
[ -f models/ko_bert_small/model.safetensors ] && [ -f models/klue_bert_base/config.json ] || { echo MODELS_MISSING; exit 1; }

# --- 1. teacher: klue/bert-base fine-tuned, analyser channel kept
if [ "${TEACHER:-0}" = 1 ]; then
  python distill/ko/make_ko_teacher_config.py $TEACHER_CFG
  rm -rf out/teacher
  python -u -m spacy train $TEACHER_CFG --output out/teacher --code $CODE \
      --paths.train $P-train.$SFX --paths.dev $P-dev.$SFX --system.seed 0 --gpu-id 0 > logs/teacher.log 2>&1
  python -u distill/ko/score_ko.py out/teacher/model-best $P-dev.$SFX $P-test.$SFX --train $P-train.$SFX \
      --json out/teacher.score.json > logs/teacher.score 2>&1
  cat logs/teacher.score | grep ko_gsd
  echo "HEADROOM GATE: compare teacher dev dep_las to the student's 74.21 (out/teacher.score.json). Need >= 77.2. Stop if not."
  exit 0
fi

# --- 2. label the silver words
if [ ! -s silver_ko/silver_labelled.spacy ]; then
  python -u distill/ko/teacher_label_ko.py --model out/teacher/model-best --in silver_ko/silver_words.spacy \
      --out silver_ko/silver_labelled.spacy --gpu > logs/label.log 2>&1 || { echo LABEL_FAILED; exit 1; }
fi
cp $P-train.$SFX corpus_mix/gold_train.spacy
cp silver_ko/silver_labelled.spacy corpus_mix/silver_labelled.spacy

# --- 3/4. six students, then scoring. Both arms get the SAME step budget AND the same LR horizon:
# the student config's warmup_linear has total_steps = 20000, after which the rate is exactly 0 (checked), so
# `--training.max_steps 40000` alone (the lzh invocation) trains nothing past step 20000 in either arm.
run() {  # arm seed
  arm=$1; s=$2
  if [ "$arm" = base ]; then TR=$P-train.$SFX; else TR=corpus_mix; fi
  rm -rf out/${arm}_s$s
  python -u -m spacy train $STUDENT_CFG --output out/${arm}_s$s --code $CODE \
      --paths.train $TR --paths.dev $P-dev.$SFX --system.seed $s \
      --training.max_steps $STEPS --training.patience $PATIENCE \
      --training.optimizer.learn_rate.total_steps $STEPS --gpu-id 0 > logs/${arm}_s$s.log 2>&1
  python -u distill/ko/score_ko.py out/${arm}_s$s/model-best $P-dev.$SFX $P-test.$SFX --train $P-train.$SFX \
      --json out/${arm}_s$s.score.json > logs/${arm}_s$s.score 2>&1
  echo "DONE ${arm}_s$s"
}
export -f run; export P SFX STUDENT_CFG CODE STEPS PATIENCE
printf '%s\n' "${RUNS:-base 0;dist 0;base 1;dist 1;base 2;dist 2}" | tr ';' '\n' | xargs -P ${PAR:-4} -L 1 bash -c 'run $0 $1'
echo ALL_DONE
