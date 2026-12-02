#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 03:00:00
# Spoken-as language pass (spoken_lang.py): serve Gemma 4 31B (fp8) on one A100, re-decide the lang of every plain Latin word in FILES.
#   FILES  '+'-joined paths / globs under ROOT (default $W/final_v7)   OUT  default $W/final_v7/spoken   SHARD i/n   LIMIT rows per file (smoke)
#   MERGE=1: no model; merge the n=SHARDS shard files into OUT/<path under ROOT> and print the flips.
#   submit -q high -v RIME=$W/rime_enc,FILES=...,SHARD=0/6 dataset_generation/data/final_v7/jobs/spoken.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing"; exit 1; }
: "${FILES:?FILES=a.jsonl+b.jsonl}"
ROOT=${ROOT:-$W/final_v7}; OUT=${OUT:-$W/final_v7/spoken}; L=$W/final_v7/logs; SEQS=${SEQS:-128}; SHARD=${SHARD:-0/1}
RIME=${RIME:-$CLUSTER_ROOT}; cd "$RIME" || exit 1
PY=${PY:-$TORCH_PY}
export PYTHONPATH=$RIME PYTHONUNBUFFERED=1
if [ "${MERGE:-0}" = 1 ]; then
  $PY -u -m dataset_generation.data.final_v7.spoken_lang --merge --files "$FILES" --root "$ROOT" --out "$OUT" --shards "${SHARDS:?SHARDS=n}"; exit $?
fi
cache_env; mkdir -p $OUT $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
cuda_uuid_to_index
date; hostname; nvidia-smi -L; echo "sha $(cat .synced_sha 2>/dev/null) SHARD=$SHARD out=$OUT"
SNAP=$GEMMA_SNAP; NAME=google/gemma-4-31B-it
test -f "$SNAP/config.json" || { echo "FAIL: no model at $SNAP"; exit 1; }
PORT=$((19900 + RANDOM % 500)); TAGX=${JOB_ID%%.*}
PATH="$VLLM_ENV/bin:$PATH" "$VLLM_ENV/bin/python" shared/jobs/serve_vllm.py serve "$SNAP" --host 127.0.0.1 --port $PORT \
  --served-model-name $NAME --dtype bfloat16 --quantization fp8 --gpu-memory-utilization 0.92 --max-model-len 8192 --max-num-seqs $SEQS \
  --enable-prefix-caching --trust-remote-code --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' > $L/vllm_spoken_$TAGX.log 2>&1 &
SPID=$!; trap "kill $SPID 2>/dev/null" EXIT
vllm_wait $PORT 150 $SPID || { echo "FAIL: vLLM did not start"; tail -60 $L/vllm_spoken_$TAGX.log; exit 1; }
echo "vLLM up $(date)"
$PY -u -m dataset_generation.data.final_v7.spoken_lang --files "$FILES" --root "$ROOT" --out "$OUT" --url http://127.0.0.1:$PORT/v1 \
  --model $NAME --workers $SEQS --shard $SHARD --limit ${LIMIT:-0} || { echo "!!!! spoken_lang FAILED"; exit 1; }
date
