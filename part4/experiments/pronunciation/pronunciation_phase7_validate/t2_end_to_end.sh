#!/bin/sh
# Phase 7 check C: score the T2 test set end to end with the package defaults (option C) and the earlier system.
export HF_HUB_OFFLINE=1
cd "$(dirname "$0")/../TTSCOMP"
P=pronunciation/.venv/bin/python
M=../pronunciation_audio_errors/data/manifest.csv
O=../pronunciation_phase7_validate/results
nice -n 10 $P -m pronunciation.score --tamil_method optionc --input_manifest $M --output_scores $O/t2_optionC.csv --details $O/t2_optionC_details.csv
