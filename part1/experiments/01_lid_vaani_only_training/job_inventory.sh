#!/bin/bash
# CPU only: district/speaker/hours inventory of Vaani Hindi + Bhojpuri shards on disk (metadata columns only).
set -uo pipefail
cd <lid_study>/lid_vaani
set +u; source <python_env>; conda activate <python_env>; set -u
export OMP_NUM_THREADS=4
python -u inventory.py | grep -v "\.parquet$"
