#!/bin/bash
# CPU only: build the blind 200-clip Hindi/Bhojpuri listening pack for ref_v3 (make_listening_pack.py).
set -uo pipefail
cd <lid_study>/lid_vaani
set +u; source <python_env>; conda activate <python_env>; set -u
python -u make_listening_pack.py --pool results/ref_v3/pool/pool_predictions.csv --split results/ref_v3/train/split.csv \
  --out listening/pack_v1
