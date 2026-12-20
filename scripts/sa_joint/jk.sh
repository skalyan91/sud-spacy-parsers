cd "$(dirname "$0")/../.."; J=${1:?working directory}/joint
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2
for f in 0 1 2 3 4; do
 .venv/bin/python -u -m spacy train training_sa_mt2_analyser_s1/model-best/config.cfg --code scripts/seg_code.py --output $J/jk$f --paths.train $J/fold$f.spacy > $J/jk$f.log 2>&1 &
done
wait; echo ALLDONE
