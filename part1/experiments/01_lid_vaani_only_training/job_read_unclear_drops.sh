#!/bin/bash
set -uo pipefail
cd <lid_study>/lid_vaani
set +u; source <python_env>; conda activate <python_env>; set -u
python -u read_unclear_drops.py
