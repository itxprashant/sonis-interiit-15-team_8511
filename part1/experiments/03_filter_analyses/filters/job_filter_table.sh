#!/bin/bash
# CPU only (8 processes): per-clip filter columns for all 287,492 clips (build_filter_table.py) -> filter_table.csv
set -uo pipefail
cd <work>/filters
set +u; source <python_env>; conda activate <python_env>; set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u build_filter_table.py
echo "exit $? $(date)"
