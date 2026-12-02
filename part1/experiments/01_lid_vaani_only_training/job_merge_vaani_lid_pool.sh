#!/bin/bash
# CPU only: score Vaani-LID_v0 vs transcript labels, side by side with ref_v3 (merge_vaani_lid_pool.py).
set -uo pipefail
cd <lid_study>/lid_vaani
set +u; source <python_env>; conda activate <python_env>; set -u
python -u merge_vaani_lid_pool.py
