#!/bin/bash
# CPU only. (1) train_ref.py with labels "hindi only if the transcript clearly shows Hindi, else bhojpuri" (all
# 13,138 transcribed clips); (2) re-score the full 490 h pool from the CLSRIL features saved by the ref_v2 pool run.
set -uo pipefail
cd <lid_study>/lid_vaani
set +u; source <python_env>; conda activate <python_env>; set -u
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ENC=<earlier_run>/vaani_490h/model_final/lid/clsril23-hf
python -u train_ref.py --labels results/vaani_jh_v1/ref_labels_v2/ref_labels.csv --scheme hindi_else_bhojpuri \
  --features features/vaani_jh_v1/parts --encoder "$ENC" --out results/ref_v3/train || exit 1
python -u predict_pool.py merge --classifier results/ref_v3/train/classifier.joblib --parts results/ref_v2/pool \
  --out results/ref_v3/pool --n 16 || exit 1
echo "DONE $(date)"
