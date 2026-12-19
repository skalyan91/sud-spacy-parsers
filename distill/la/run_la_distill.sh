#!/usr/bin/env bash
# Teacher-to-student parser distillation for la (modelled on scripts/run_lzh_distill.sh). NOT RUN as of 2026-10-31.
#
# Phases (default all; or `bash distill/la/run_la_distill.sh teacher|label|students|score`):
#   teacher   fine-tune the transformer teacher                         (GPU; ~$1 on an A40 per 20k steps)
#   label     the teacher parses the clean silver words                 (GPU recommended; CPU works, slowly)
#   students  six students, same recipe: gold only (base) vs gold + silver (dist), seeds 0-2   (CPU is fine: no torch)
#   score     each student on the ruled dev and test, gold tokens, whole docs
# Same step budget, patience and LAS-only selector for both arms, so the only difference is the training data.
#
# Run from the repo root of a checkout that has: .venv or /workspace/venv, the gitignored data (training_la_aug_lemma/model-best for
# the frozen morphologiser+lemmatiser, scripts/la_lemmavec_96.npz), distill/la/corpus_la_ruled_20261031 and distill/la/silver.
# THREADS: single-threaded BLAS and several concurrent students, as in lzh (123 default threads per student was the lzh failure).
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
D=distill/la
C=$D/corpus_la_ruled_20261031
P=la_ittbproiel-sud
TRAIN=$C/$P-train.relabeled_ext.macron.udep_ruled.spacy
DEV=$C/dev
TEST=$C/$P-test.relabeled_ext.udep_ruled.spacy
DEVP=$C/$P-dev.relabeled_ext.udep_ruled.spacy
TEACHER=${TEACHER:-$D/out/teacher/model-best}
CODE=${CODE:-scripts/seg_code.py}          # students need no torch
STUDENT_GPU=${STUDENT_GPU:--1}             # -1 = CPU. On a pod set 0 (thinc needs cupy); expect ~4 concurrent per A40
mkdir -p $D/logs $D/out $D/corpus_mix

phase=${1:-all}

do_teacher() {
  [ -s $D/labels_la_ruled/parser.json ] || { echo MISSING_LABELS; exit 1; }
  $PY -u -m spacy train $D/config_la_teacher_ft.cfg --output $D/out/teacher --code $D/la_teacher_code.py \
      --paths.train $TRAIN --paths.dev $DEV --gpu-id 0 > $D/logs/teacher.log 2>&1 || { echo TEACHER_FAILED; exit 1; }
  $PY -u $D/score_bare_la.py $D/out/teacher/model-best $DEVP $TEST > $D/logs/teacher.score 2>&1
  echo "HEADROOM GATE: teacher dev LAS must beat the student's by >= 3 (student-base dev LAS comes from base_s*.score):"; cat $D/logs/teacher.score
}

do_label() {
  if [ ! -s $D/silver/silver_labelled.spacy ]; then
    $PY -u $D/teacher_label_la.py --model $TEACHER --in $D/silver/silver_words.spacy --out $D/silver/silver_labelled.spacy \
        ${LABEL_GPU:+--gpu} > $D/logs/label.log 2>&1 || { echo LABEL_FAILED; exit 1; }
  fi
}

run() {  # arm seed
  arm=$1; s=$2
  if [ "$arm" = base ]; then TR=$TRAIN; else TR=$D/corpus_mix; fi
  rm -rf $D/out/${arm}_s$s
  $PY -u -m spacy train $D/config_la_student.cfg --output $D/out/${arm}_s$s --code $CODE \
      --paths.train $TR --paths.dev $DEV --system.seed $s --corpora.train.augmenter.seed $s \
      --training.max_steps 40000 --training.patience 6000 --gpu-id $STUDENT_GPU > $D/logs/${arm}_s$s.log 2>&1
  $PY -u $D/score_bare_la.py $D/out/${arm}_s$s/model-best $DEVP $TEST > $D/logs/${arm}_s$s.score 2>&1
  echo "DONE ${arm}_s$s"
}
export -f run
export D PY TRAIN DEV TEST DEVP CODE STUDENT_GPU

do_students() {
  # the base arm needs no silver, so `RUNS="base 0" ... students` works before the teacher exists (it is the headroom gate's baseline)
  if printf '%s' "${RUNS:-dist}" | grep -q dist; then
    [ -s $D/silver/silver_labelled.spacy ] || { echo "NO_SILVER_LABELS: run the label phase"; exit 1; }
    cp $TRAIN $D/corpus_mix/gold_train.spacy
    cp $D/silver/silver_labelled.spacy $D/corpus_mix/silver_labelled.spacy
  fi
  # RUNS="base 2;dist 2" PAR=2 starts a subset
  printf '%s\n' "${RUNS:-base 0;dist 0;base 1;dist 1;base 2;dist 2}" | tr ';' '\n' | xargs -P ${PAR:-3} -L 1 bash -c 'run $0 $1'
}

do_score() {
  for f in $D/logs/*_s?.score; do echo "== $f"; cat $f; done
  $PY $D/decide.py $D/logs
}

case "$phase" in
  teacher) do_teacher ;;
  label) do_label ;;
  students) do_students ;;
  score) do_score ;;
  all) do_teacher; do_label; do_students; do_score ;;
  *) echo "unknown phase $phase"; exit 1 ;;
esac
echo ALL_DONE
