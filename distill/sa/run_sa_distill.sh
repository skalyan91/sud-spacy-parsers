#!/usr/bin/env bash
# Teacher-to-student distillation for sa, modelled on scripts/run_lzh_distill.sh. NOT RUN. Read README.md first:
# it argues the headroom gate will probably ABORT, and this script is built so that it stops there cheaply.
#
#   STAGE=silver   build clean DCS silver (CPU, ~3 min)                              -> silver_sa/
#   STAGE=gate     student x3 seeds vs teacher x3 seeds, dev-selected               -> exit 3 if headroom < +3.0 dev LAS
#   STAGE=label    best-dev teacher seed parses the silver (single-root trees)      -> silver_sa/silver_labelled.spacy
#   STAGE=final    6 students: gold-only (base) vs gold+silver (dist), seeds 0-2    -> report_sa.py final
#   STAGE=all      silver, gate, label, final in order (the default)
#
# The student IS the shipped recipe (train_arcfactored.py, release flags) so a winning student packages with the
# unchanged seal_sa_arcfactored.py. The teacher is the same recipe plus a Hugging Face encoder as an extra input.
#
# CPU, not GPU, is the bottleneck: the decoder is hand-rolled numpy (about 30 min/epoch on the Mac). A pod only helps
# the teacher's encoder, and only if it has many cores; do NOT size a pod for the GPU alone.
#
# SELECTION IS ON DEV. train_arcfactored picks the saved epoch by "test" LAS, so dev is passed as its test corpus and
# the real test is scored from the saved checkpoint afterwards (see sa_arcfactored_wrap.py). The shipped 56.69 was
# selected on test and is NOT the baseline of this protocol; the baseline is re-measured here, 3 seeds, same code.
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
export OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4} OPENBLAS_NUM_THREADS=${THREADS:-4} VECLIB_MAXIMUM_THREADS=${THREADS:-4}
export VIDYUT_DATA=${VIDYUT_DATA:-$PWD/vidyut-data/kosha}   # the analyser channel of the upstream pipes; absent => hard error by design
[ -d "$VIDYUT_DATA" ] || { echo "VIDYUT_DATA=$VIDYUT_DATA missing (python -c \"import vidyut; vidyut.download_data('vidyut-data')\")"; exit 1; }

D=distill/sa
# CORPUS. A default that names the right generation is the fix (hazard 2): the subtype-preserving rebuild, NOT
# corpus_sa_mwt_rl2/*.spacy (what LANGS["sa"] still names, and what 0.4.2 trained on). Override with CORPUS=... only
# deliberately, and then the baseline must be the same corpus.
C=${CORPUS:-$D/corpus_rl2conllu_rebuild}
TR=$C/train.csl_mwt.spacy
DEV=$C/sa_vedic-sud-dev.relabeled_ext.csl_mwt.spacy
TEST=$C/sa_vedic-sud-test.relabeled_ext.csl_mwt.spacy
OUT=${OUT:-$D/out}; SILVER=$D/silver_sa
TEACHER=${TEACHER:-tanuj437/SanskritBERT}     # see README "candidates"; the others need only the id changed
TFLAGS=${TFLAGS:---teacher-width 256}          # add --teacher-freeze for the cheap frozen pilot
SENT=${SENT:-20000}                            # ~170k tokens, i.e. 1:1 with the gold train (60000 = the lzh-sized 3:1)
TOKENS=${TOKENS:-dcs}                          # dcs = gold DCS tokens (recommended first test); released = shipped tokeniser
EPOCHS=${EPOCHS:-10}
mkdir -p "$OUT" "$SILVER"

# the release recipe, verbatim from CLAUDE.md (sa 0.4.1) + seeds
RECIPE="--lang sa --joint --bilstm --joint-label --agreement --direction --pos --lemvec --feat --presegment --batch 32 --dropout 0.2 --decay 0.95 --epochs $EPOCHS"

train() {  # name  train.spacy  seed  [extra wrapper args]
  name=$1; trn=$2; seed=$3; shift 3
  [ -s "$OUT/$name/meta.json" ] && { echo "SKIP $name (done)"; return; }
  $PY -u $D/sa_arcfactored_wrap.py --corpus-train "$trn" --corpus-dev "$DEV" --corpus-test "$DEV" "$@" -- \
      $RECIPE --seed "$seed" --save "$OUT/$name" > "$OUT/$name.log" 2>&1 || { echo "TRAIN_FAILED $name"; return 1; }
  # real test, from the dev-selected checkpoint (same wrapper flags: a teacher checkpoint needs its encoder rebuilt)
  $PY -u $D/sa_arcfactored_wrap.py --corpus-train "$trn" --corpus-dev "$DEV" --corpus-test "$TEST" "$@" -- \
      $RECIPE --epochs 1 --seed "$seed" --eval-ckpt "$OUT/$name" > "$OUT/$name.test.log" 2>&1
  echo "DONE $name  $(grep -h 'epoch 0' "$OUT/$name.test.log" | tail -1)"
}

stage_silver() {
  [ -s "$SILVER/silver_words.spacy" ] && { echo "silver exists"; return; }
  $PY $D/build_sa_silver.py selftest || exit 1
  $PY $D/build_sa_silver.py build --out "$SILVER" --sentences "$SENT" --tokenise --tokens "$TOKENS" --shingle 16 || exit 1
}

stage_gate() {
  # student x3 and teacher x3, two at a time (BLAS threads x 2 must fit the machine)
  for s in 0 1 2; do
    train student_s$s "$TR" $s &
    train teacher_s$s "$TR" $s --teacher "$TEACHER" $TFLAGS &
    wait
  done
  $PY $D/report_sa.py gate "$OUT"; rc=$?
  [ $rc -eq 0 ] || { echo "HEADROOM GATE FAILED (rc=$rc): stop here. Nothing downstream is worth running."; exit $rc; }
}

stage_label() {
  best=$($PY - <<E
import json
r=[(json.load(open("$OUT/teacher_s%d/meta.json"%s))["las"], s) for s in (0,1,2)]
print(max(r)[1])
E
)
  echo "labelling with teacher_s$best"
  # IMPORTANT: --eval-ckpt re-trains nothing, but loads the full gold train to rebuild label/feature vocabularies.
  $PY -u $D/sa_arcfactored_wrap.py --corpus-train "$TR" --corpus-dev "$DEV" --corpus-test "$TEST" --teacher "$TEACHER" $TFLAGS \
      --label "$SILVER/silver_labelled.spacy" -- $RECIPE --epochs 1 --seed "$best" \
      --eval-ckpt "$OUT/teacher_s$best" --test-corpus "$SILVER/silver_words.spacy" > "$OUT/label.log" 2>&1 || { echo LABEL_FAILED; exit 1; }
  $PY $D/sa_arcfactored_wrap.py --mix "$TR" "$SILVER/silver_labelled.spacy" "$SILVER/train_mix.spacy" \
      --conf-json "$SILVER/silver_labelled.conf.json" --min-conf "${MIN_CONF:-0.0}"
}

stage_final() {
  for s in 0 1 2; do
    train base_s$s "$TR" $s &
    train dist_s$s "$SILVER/train_mix.spacy" $s &
    wait
  done
  $PY $D/report_sa.py final "$OUT"
  echo "NB a gain on GOLD-token bare-decoder LAS is not a release claim: re-run scripts/eval_sa_raw.py end to end (hazard 11),"
  echo "   score the 60-sentence clean UFAL holdout (494 tokens) as a SECONDARY number only, and never quote the 230-sentence"
  echo "   UFAL set: 170 of its sentences are in the training split."
}

case "${STAGE:-all}" in
  silver) stage_silver ;;
  gate)   stage_gate ;;
  label)  stage_label ;;
  final)  stage_final ;;
  all)    stage_silver; stage_gate; stage_label; stage_final ;;
  *) echo "STAGE=silver|gate|label|final|all"; exit 2 ;;
esac
echo ALL_DONE
