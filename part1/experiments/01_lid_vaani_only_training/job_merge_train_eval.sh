#!/bin/bash
#
# What (CPU only): merge the N feature shards, train the linear head on frozen CLSRIL-23 features (train.py: best
#   validation accuracy -> best.pt, curves, classifier.joblib, sklearn cross-check), then evaluate.py (500 comparison
#   clips + ASR CER of kept/dropped, old vs new filter).
# Run after all feature shards finish: N=8 TAG=vaani_jh_v1 bash job_merge_train_eval.sh > logs/vaani_jh_v1/train.log 2>&1
set -uo pipefail
cd <lid_study>/lid_vaani
set +u; source <python_env>; conda activate <python_env>; set -u
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
N=${N:?}; TAG=${TAG:?}
ENC=<earlier_run>/vaani_490h/model_final/lid/clsril23-hf
F=features/$TAG/parts
python -u merge.py --splits splits/$TAG --parts $F --n "$N" || exit 1
python -u train.py --features $F --encoder "$ENC" --out results/$TAG/train || exit 1
python -u evaluate.py --classifier results/$TAG/train/classifier.joblib --features $F --out results/$TAG/eval || exit 1
echo "DONE $(date)"
