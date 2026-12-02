#!/bin/sh
export HF_HUB_OFFLINE=1
H=$(cd "$(dirname "$0")" && pwd); cd "$H/../TTSCOMP"
pronunciation/.venv/bin/python -m pronunciation.score --input_manifest $H/../pronunciation_audio_errors/data/manifest.csv \
  --output_scores $H/results/t2_optionC.csv --details $H/results/t2_optionC_details.csv --tamil_method optionc > $H/results/t2_optionC.log 2>&1
cd "$H" && ../TTSCOMP/pronunciation/.venv/bin/python t2_auc_recorded.py > results/b4.txt 2>&1
cat results/b4.txt
