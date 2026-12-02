#!/bin/bash
#
# What: CLSRIL-23 pooled features for shard K of N of the lid_vaani task list (train/valid/test parquet clips +
#       500 comparison clips + transcribed ASR set). One shard per GPU; run N of these in parallel, then run
#       job_merge_train_eval.sh after all of them finish.
# Run: for k in $(seq 0 7); do K=$k N=8 TAG=vaani_jh_v1 bash job_extract_shard.sh \
#        > logs/vaani_jh_v1/feat_$k.log 2>&1; done   (one GPU per shard)
set -uo pipefail
cd <lid_study>/lid_vaani
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load cuda/13.0
set +u; source <python_env>; conda activate <python_env>; set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
K=${K:?}; N=${N:?}; TAG=${TAG:?}
echo "host: $(hostname)  shard $K/$N  $(date)"
[ -r splits/$TAG/train.csv ] || { echo "PREFLIGHT FAIL: splits/$TAG"; exit 1; }
python -c "import torch, soundfile, scipy, pyarrow; from transformers import Wav2Vec2Model; assert torch.cuda.is_available()" \
  || { echo "PREFLIGHT FAIL: imports/GPU"; exit 1; }
python -u extract_shard.py --splits splits/$TAG --out features/$TAG/parts --k "$K" --n "$N"
echo "exit $? $(date)"
