#!/bin/bash
# CPU only: seeded random 50% ByT5 assignment over all clips (draw.py)
set -uo pipefail
cd <work>/byt5_all
set +u; source <python_env>; conda activate <python_env>; set -u
python -u draw.py
