#!/bin/bash
# resources: 16 CPUs, 1 GPU
# time limit: 01:00:00
# Serve Gemma 4 31B with vLLM on this node and tag $ROWS (default dataset_generation/data/gemma_labels/out/clean/rows.jsonl; resumable).
# Submit from the repo root (see ../README.md for -o/-e):
#   submit -v RIME=$PWD,VLLM_ENV=...,GEMMA_SNAP=...,SHARD=0/1,LIMIT=0,TAG=full -l walltime=HH:MM:SS dataset_generation/data/gemma_labels/jobs/tag.sh
#   (smoke: -q debug, LIMIT=300). VLLM_ENV = env with vllm; GEMMA_SNAP = local google/gemma-4-31B-it snapshot dir; both default from
#   cluster.env (submit from the repo root, docs/cluster/cluster.md), so -v VLLM_ENV=...,GEMMA_SNAP=... is only an override.
# 2 GPUs: add -l select=1:ncpus=32:ngpus=2 and -v ...,TP=2,SEQS=512,WORKERS=512
# Another prompt: -v ...,PROMPT=<path/to/prompt.py>,MAXLEN=12288 (a 60-word reply needs about 8,100 tokens with the longer prompts)
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -eo pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
cd "${RIME:?set RIME to the repo root}"
G=dataset_generation/data/gemma_labels; O=$G/out
SHARD=${SHARD:-0/1}; LIMIT=${LIMIT:-0}; TAG=${TAG:-run}; TP=${TP:-1}; SEQS=${SEQS:-256}; WORKERS=${WORKERS:-256}; PACK=${PACK:-1}; GOLD=${GOLD:-0}; QUANT=${QUANT:-}; PROMPT=${PROMPT:-prompt}; ROWS=${ROWS:-$O/clean/rows.jsonl}; MAXLEN=${MAXLEN:-8192}
ENV=${VLLM_ENV:?set VLLM_ENV to a python env with vllm}
SNAP=${GEMMA_SNAP:?set GEMMA_SNAP to the local gemma-4-31B-it snapshot}
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
export PATH=$ENV/bin:$PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
cuda_uuid_to_index                                                   # batch gives UUIDs; vLLM wants indices
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES TP=$TP SEQS=$SEQS QUANT=${QUANT:-none}"
QARG=""; [ -n "$QUANT" ] && QARG="--quantization $QUANT"
PORT=$((18200 + RANDOM % 500)); mkdir -p $O/logs $O/tag
date; hostname; nvidia-smi -L
python shared/jobs/serve_vllm.py serve $SNAP --host 127.0.0.1 --port $PORT --served-model-name google/gemma-4-31B-it \
  --dtype bfloat16 --tensor-parallel-size $TP --gpu-memory-utilization 0.92 --max-model-len $MAXLEN --max-num-seqs $SEQS --enable-prefix-caching $QARG \
  --trust-remote-code --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' > $O/logs/vllm_${TAG}.log 2>&1 &
SPID=$!; trap "kill $SPID 2>/dev/null" EXIT
vllm_wait $PORT 120 || { echo "FAIL: vLLM did not start"; tail -40 $O/logs/vllm_${TAG}.log; exit 1; }
echo "vLLM up $(date)"
if [ "$GOLD" = "1" ]; then                                         # quality check on the 425 gold replies first
  python -u $G/tag.py --rows ${GOLD_ROWS:?set GOLD_ROWS for GOLD=1} --splits gold --out $O/tag/gold_${TAG}.jsonl --url http://127.0.0.1:$PORT/v1 \
    --pack $PACK --workers $WORKERS --prompt $PROMPT
fi
python -u $G/tag.py --rows $ROWS --out $O/tag/tags_${TAG}.jsonl --url http://127.0.0.1:$PORT/v1 \
  --shard $SHARD --limit $LIMIT --workers $WORKERS --pack $PACK --prompt $PROMPT
date
