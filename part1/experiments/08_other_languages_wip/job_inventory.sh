#!/bin/bash
# CPU only: clip/hour/transcript counts per Part 1 language from the Vaani parquet (no audio read).
set -uo pipefail
cd <work>/other_langs
set +u; source <python_env>; conda activate <python_env>; set -u
export OMP_NUM_THREADS=4
python -u inventory.py
echo "exit $? $(date)"
