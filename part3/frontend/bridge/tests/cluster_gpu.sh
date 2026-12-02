#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 00:30:00
# GPU parity checks of frontend/bridge against the real OmniVoice model (test_gpu.py). Code synced to $CODE.
#   submit -v CODE=<synced repo> frontend/bridge/tests/cluster_gpu.sh     (from the repo root)
# Site values (W, M, TORCH_PY) come from cluster.env (docs/cluster/cluster.md).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -euo pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env lives there
source "$CLUSTER_ROOT/cluster.env" || { echo "!!!! cluster.env missing in $CLUSTER_ROOT"; exit 1; }
CODE=${CODE:-$W/bridge/code}; RUN_DIR=$W/bridge/gpu_check; mkdir -p "$RUN_DIR/cache/tmp" "$W/logs"
LOG="$W/logs/bridge_gpu_${JOB_ID:-nojob}.log"; exec > >(tee -a "$LOG") 2>&1
[ -n "${JOB_ID:-}" ] || { echo "run inside submit"; exit 2; }
set +u; source /etc/profile.d/modules.sh; module load cuda/12.6; set -u
PY=${PY:-$TORCH_PY}; export PATH="${PY%/*}:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$CODE:$W/bridge/pylib"   # pytest is not in the study env: a pure-python copy in the sandbox
export TMPDIR="$RUN_DIR/cache/tmp" XDG_CACHE_HOME="$RUN_DIR/cache" HF_HOME="$RUN_DIR/cache/hf" PYTHONPYCACHEPREFIX="$RUN_DIR/cache/pycache"
export RIME_OMNIVOICE="$M/omnivoice"
cd "$CODE"
python -c "import torch, omnivoice; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -m pytest frontend/bridge/tests -q -p no:cacheprovider -rs
echo "done $(date -Is)"
