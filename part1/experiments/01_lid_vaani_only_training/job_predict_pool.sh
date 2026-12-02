#!/bin/bash
# One shard (K of N) of predict_pool.py over the full Vaani Bhojpuri pool (amplitude-processed WAVs of the 490 h run):
# CLSRIL-23 features (saved) + P(hindi) from CLASSIFIER. Merge with job_predict_pool_merge.sh (CPU) afterwards.
set -uo pipefail
cd <lid_study>/lid_vaani
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load cuda/13.0
set +u; source <python_env>; conda activate <python_env>; set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
K=${K:?}; N=${N:?}; CLASSIFIER=${CLASSIFIER:?}; OUT=${OUT:?}
echo "host $(hostname) shard $K/$N $(date)"
python -c "import torch, soundfile, scipy, joblib; from transformers import Wav2Vec2Model; assert torch.cuda.is_available()" || { echo PREFLIGHT FAIL; exit 1; }
python -u predict_pool.py shard --classifier "$CLASSIFIER" --out "$OUT" --k "$K" --n "$N"
echo "exit $? $(date)"
