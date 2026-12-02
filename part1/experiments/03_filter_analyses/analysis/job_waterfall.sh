#!/bin/bash
# CPU only: clips/hours left after each Part 1 pipeline step -> results/waterfall.csv
set -uo pipefail
cd <work>/analysis
set +u; source <python_env>; conda activate <python_env>; set -u
export OMP_NUM_THREADS=4
python -u waterfall.py
echo "exit $? $(date)"
