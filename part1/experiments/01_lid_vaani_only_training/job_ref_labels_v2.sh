#!/bin/bash
# CPU only: grammar-marker language labels from the human reference transcripts of the transcribed Vaani Bhojpuri
# set; scores the old and the new audio filter against them (ref_labels.py).
set -uo pipefail
cd <lid_study>/lid_vaani
set +u; source <python_env>; conda activate <python_env>; set -u
python -u ref_labels.py --asr-predictions results/vaani_jh_v1/eval/asr_set_predictions.csv --out results/vaani_jh_v1/ref_labels_v2 --markers v2
