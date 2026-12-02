#!/bin/bash
# CPU only: ASR manifest of every Vaani Bhojpuri clip (build_manifest.py) -> manifests/{all_clips,todo,smoke}.csv
set -uo pipefail
cd <work>/asr_all
set +u; source <python_env>; conda activate <python_env>; set -u
python -u build_manifest.py --out manifests --smoke 16
