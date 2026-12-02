#!/bin/bash
#
# Spelling rules + ByT5 (pipeline's own post_asr.run_byt5, mode 'all') on shard K of N of manifests/$SET.csv.
# Run:   smoke: SET=smoke K=0 N=1 bash job_byt5_shard.sh > logs/byt5_smoke.log 2>&1
#        full:  for k in $(seq 0 $((N-1))); do SET=todo K=$k N=$N bash job_byt5_shard.sh > logs/todo_$k.log 2>&1; done   (one GPU per shard)
set -uo pipefail
cd <work>/byt5_all
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load cuda/13.0
set +u; source <python_env>; conda activate <python_env>; set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
SET=${SET:?}; K=${K:?}; N=${N:?}
M=<earlier_run>/vaani_490h/model_final/byt5
echo "host $(hostname) set $SET shard $K/$N $(date)"
for f in manifests/$SET.csv $M/byt5_best/model.safetensors $M/artifacts/conv3a.json $M/artifacts/cap.json; do
  [ -r "$f" ] || { echo "PREFLIGHT FAIL: $f"; exit 1; }; done
python -c "import torch, jiwer, transformers; assert torch.cuda.is_available()" || { echo "PREFLIGHT FAIL: imports/GPU"; exit 1; }
start=$(date +%s)
python -u byt5_shard.py --manifest manifests/$SET.csv --out runs/$SET/shard_$(printf %02d $K)of$N --k "$K" --n "$N" | grep -v "^post-ASR [0-9]"
echo "exit $? $(date)  elapsed $(( $(date +%s) - start )) s"
