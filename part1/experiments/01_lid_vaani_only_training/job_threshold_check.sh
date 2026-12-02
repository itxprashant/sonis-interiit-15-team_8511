#!/bin/bash
set -uo pipefail
cd <lid_study>/lid_vaani
set +u; source <python_env>; conda activate <python_env>; set -u
python -u threshold_check.py | tee results/ref_v2/pool/threshold_check.json
