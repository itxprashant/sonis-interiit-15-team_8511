#!/bin/bash
# CPU only: train the CLSRIL-23 + linear LID on transcript grammar-marker labels (train_ref.py) from cached features.
# Run: LABELS=results/vaani_jh_v1/ref_labels_v2/ref_labels.csv TAG=ref_v2 bash job_train_ref.sh > logs/vaani_jh_v1/train_ref_v2.log 2>&1
set -uo pipefail
cd <lid_study>/lid_vaani
set +u; source <python_env>; conda activate <python_env>; set -u
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
LABELS=${LABELS:?}; TAG=${TAG:?}
ENC=<earlier_run>/vaani_490h/model_final/lid/clsril23-hf
python -u train_ref.py --labels "$LABELS" --features features/vaani_jh_v1/parts --encoder "$ENC" --out results/$TAG/train
echo "exit $? $(date)"
