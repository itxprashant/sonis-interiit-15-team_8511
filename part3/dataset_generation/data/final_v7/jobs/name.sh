#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 03:00:00
# NAME pass (docs/plans/endterm_tagger_renderer_fixes.md #9): serve ONE open model and run name_pass.py on SETS.
#   MODEL  gemma | qwen     SETS  '+'-joined files in $D (default train_v7+v5dev+synth_dev)  LIMIT rows per set (smoke 50)
#   SHARD  i/n -> <SET>.<model>.s<i>of<n>.jsonl in $W/final_v7/names (resumable)
#   smoke: submit -q debug -l walltime=00:30:00 -v MODEL=gemma,LIMIT=50,OUTTAG=smoke dataset_generation/data/final_v7/jobs/name.sh
#   full:  submit -v MODEL=qwen,SHARD=0/4 dataset_generation/data/final_v7/jobs/name.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
D=${D:-$W/final_v7/data}; L=$W/final_v7/logs
: "${MODEL:?MODEL=gemma|qwen}"
SETS=${SETS:-train_v7+v5dev+synth_dev}; LIMIT=${LIMIT:-0}; SEQS=${SEQS:-64}; MAXLEN=${MAXLEN:-16384}
SHARD=${SHARD:-0/1}; SFX=""; [ "$SHARD" != "0/1" ] && SFX=".s${SHARD%/*}of${SHARD#*/}"
O=$W/final_v7/names${OUTTAG:+_$OUTTAG}
RIME=${RIME:-$W/rime_v5r}; cd "$RIME" || exit 1
PY=${PY:-$TORCH_PY}   # client: python 3.13 (shared/ needs StrEnum)
case $MODEL in
  gemma) SNAP=$GEMMA_SNAP
         NAME=google/gemma-4-31B-it; MM='{"image":0,"audio":0,"video":0}'; Q="--quantization fp8" ;;
  qwen)  SNAP=$QWEN
         NAME=Qwen/Qwen3.8-27B; MM='{"image":0,"video":0}'; Q="" ;;
  *) echo "unknown MODEL $MODEL"; exit 2 ;;
esac
cache_env; mkdir -p $O $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$RIME
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
cuda_uuid_to_index                                                         # batch gives UUIDs; vLLM wants indices
date; hostname; nvidia-smi -L; echo "sha $(cat .synced_sha 2>/dev/null) MODEL=$MODEL SETS=$SETS LIMIT=$LIMIT SHARD=$SHARD out=$O"
test -f "$SNAP/config.json" || { echo "FAIL: no model at $SNAP"; exit 1; }
PORT=$((19400 + RANDOM % 500)); TAGX=${JOB_ID%%.*}
PATH="$VLLM_ENV/bin:$PATH" "$VLLM_ENV/bin/python" shared/jobs/serve_vllm.py serve "$SNAP" --host 127.0.0.1 --port $PORT \
  --served-model-name $NAME --dtype bfloat16 $Q --gpu-memory-utilization 0.92 --max-model-len $MAXLEN --max-num-seqs $SEQS \
  --enable-prefix-caching --trust-remote-code --limit-mm-per-prompt "$MM" > $L/vllm_${MODEL}_$TAGX.log 2>&1 &
SPID=$!; trap "kill $SPID 2>/dev/null" EXIT
vllm_wait $PORT 150 $SPID || { echo "FAIL: vLLM did not start"; tail -60 $L/vllm_${MODEL}_$TAGX.log; exit 1; }
echo "vLLM up $(date)"
for SET in ${SETS//+/ }; do
  echo "==== $SET $(date +%T)"
  test -s $D/$SET.jsonl || { echo "!!!! no $D/$SET.jsonl"; continue; }
  $PY -u dataset_generation/data/final_v7/name_pass.py --rows $D/$SET.jsonl --out $O/$SET.$MODEL$SFX.jsonl --url http://127.0.0.1:$PORT/v1 \
    --model $NAME --workers $SEQS --limit $LIMIT --shard $SHARD || echo "!!!! $SET FAILED"
  echo "$SET: $(wc -l < $O/$SET.$MODEL$SFX.jsonl) rows written"
done
date
