#!/bin/bash
# Vaani-LID_v0 (models/vaani-lid-v0 @ df5a1394) on shard K of N of the FULL Vaani Bhojpuri pool (287,456 amplitude-processed WAVs, lid_report.csv).
set -uo pipefail
cd <lid_study>/lid_eval
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load cuda/13.0
set +u; source <python_env>; conda activate <python_env>; set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
K=${K:?}; N=${N:?}
V=<lid_study>/lid_vaani
python -u vaani_lid.py --manifest <earlier_run>/vaani_490h/runs/full_1gpu8/lid/lid_report.csv --path-column audio_path \
  --model <models>/vaani-lid-v0 --turbo-config <models>/whisper-large-v3-turbo \
  --out $V/results/vaani_lid_pool/shard32_$K --shard "$K" --num-shards "$N" | grep -v "^vaani-lid [0-9]"
echo "exit $? $(date)"
