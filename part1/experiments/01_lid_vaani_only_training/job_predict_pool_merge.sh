#!/bin/bash
# CPU only: merge predict_pool.py shards, per-district hours dropped at thresholds 0.5/0.7/0.9 vs the old filter.
set -uo pipefail
cd <lid_study>/lid_vaani
set +u; source <python_env>; conda activate <python_env>; set -u
N=${N:?}; CLASSIFIER=${CLASSIFIER:?}; OUT=${OUT:?}
python -u predict_pool.py merge --classifier "$CLASSIFIER" --out "$OUT" --n "$N"
echo "exit $? $(date)"
