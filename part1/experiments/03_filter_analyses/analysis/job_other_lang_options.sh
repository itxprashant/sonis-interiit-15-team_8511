#!/bin/bash
# CPU only: CER vs human transcripts for the other-language filter and the confidence curve (cer_filters.py)
set -uo pipefail
cd <work>/analysis
set +u; source <python_env>; conda activate <python_env>; set -u
export OMP_NUM_THREADS=4
python -u other_lang_options.py | tee results/other_lang_options.json
echo "exit $? $(date)"
