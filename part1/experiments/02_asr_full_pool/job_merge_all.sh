#!/bin/bash
# CPU only: one table of transcripts for every Vaani Bhojpuri clip (merge_all.py) -> all_transcripts.csv
set -uo pipefail
cd <work>/asr_all
set +u; source <python_env>; conda activate <python_env>; set -u
python -u merge_all.py
