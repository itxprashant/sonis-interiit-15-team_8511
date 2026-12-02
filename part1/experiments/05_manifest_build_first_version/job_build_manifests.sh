#!/bin/bash
# CPU only: pipeline_manifest.csv + baseline check/rebuild (build_manifests.py). Reads the Vaani parquet transcript and
# audio columns (pinned revision), the ASR/ByT5/filter tables of Part_1_Full, and the amplitude report hashes.
set -uo pipefail
cd <work>/manifests
set +u; source <python_env>; conda activate <python_env>; set -u
export OMP_NUM_THREADS=4
python -u build_manifests.py
echo "exit $? $(date)"
