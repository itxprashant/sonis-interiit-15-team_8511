#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 06:00:00
# Final tagger run, second read (docs/plans/final_tagger_run.md §4.3): serve ONE open model on one A100 and run label.py on TASKS.
#   MODEL  gemma (Gemma 4 31B, fp8) | qwen (Qwen3.8-27B)
#   TASKS  '+'-joined SET:PASSES, SET = $D/<SET>.jsonl, PASSES = tag+value | value. Default: eval:tag+value+read:tag+value+value:value
#          -> $D/../labels/<SET>.<model>.jsonl (resumable: rows already written are skipped, so a timed-out job is simply re-sent)
#   LIMIT  rows per task (0 = all; smoke 50)   SEQS  vLLM max-num-seqs and client workers (64: at 256 the KV cache fills and
#          decoding starves, ~1 row/s instead of ~3; 28 Nov)
#   DATA_SFX  _new reads the endterm cells' set ($W/final_v7/data_new/gen.jsonl, from gen.sh CELLS=new); default: the v7 data dir
#   PROMPT v7a (default, reproduces old runs) | v7c (C2: v7b + product / Unicode math / homograph conventions) | v7b (endterm fixes: NAME = any proper noun, mixed fraction, count vs ID, h.mm clock,
#          Bhojpuri आ). The output rows record label_prompt = sha1 of that prompt; name the OUTTAG / task so v7a and v7b files never mix.
#   SHARD  i/n: label only rows with index % n == i, into <SET>.<model>.s<i>of<n>.jsonl (one GPU per shard; Gemma ~3.3 rows/s,
#          Qwen ~1.7 rows/s on tag+value). reconcile.py reads the shard files with the unsharded one.
# Log dir must exist (mkdir -p $W/final_v7/logs). Code: $W/rime_v5r (CLUSTER_RIME=$W/rime_v5r shared/jobs/sync.sh).
#   smoke: submit -q debug -l walltime=00:30:00 -v MODEL=gemma,LIMIT=50,OUTTAG=smoke dataset_generation/data/final_v7/jobs/label.sh
#   full:  submit -v MODEL=gemma dataset_generation/data/final_v7/jobs/label.sh
#   shard: submit -l walltime=03:00:00 -v MODEL=qwen,TASKS=read:tag+value,SHARD=0/4 dataset_generation/data/final_v7/jobs/label.sh
# Site values (W, VLLM_ENV, TORCH_PY, GEMMA_SNAP, QWEN) come from cluster.env; submit from the repo root (docs/cluster/cluster.md).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
D=${D:-$W/final_v7/data${DATA_SFX:-}}; L=$W/final_v7/logs
: "${MODEL:?MODEL=gemma|qwen}"
TASKS=${TASKS:-eval:tag+value+read:tag+value+value:value}; LIMIT=${LIMIT:-0}; SEQS=${SEQS:-64}; MAXLEN=${MAXLEN:-16384}
PROMPT=${PROMPT:-v7a}; SHARD=${SHARD:-0/1}; SFX=""; [ "$SHARD" != "0/1" ] && SFX=".s${SHARD%/*}of${SHARD#*/}"
O=$W/final_v7/labels${OUTTAG:+_$OUTTAG}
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
date; hostname; nvidia-smi -L; echo "sha $(cat .synced_sha 2>/dev/null) MODEL=$MODEL PROMPT=$PROMPT TASKS=$TASKS LIMIT=$LIMIT SHARD=$SHARD out=$O"
test -f "$SNAP/config.json" || { echo "FAIL: no model at $SNAP"; exit 1; }
PORT=$((19400 + RANDOM % 500)); TAGX=${JOB_ID%%.*}
PATH="$VLLM_ENV/bin:$PATH" "$VLLM_ENV/bin/python" shared/jobs/serve_vllm.py serve "$SNAP" --host 127.0.0.1 --port $PORT \
  --served-model-name $NAME --dtype bfloat16 $Q --gpu-memory-utilization 0.92 --max-model-len $MAXLEN --max-num-seqs $SEQS \
  --enable-prefix-caching --trust-remote-code --limit-mm-per-prompt "$MM" > $L/vllm_${MODEL}_$TAGX.log 2>&1 &
SPID=$!; trap "kill $SPID 2>/dev/null" EXIT
vllm_wait $PORT 150 $SPID || { echo "FAIL: vLLM did not start"; tail -60 $L/vllm_${MODEL}_$TAGX.log; exit 1; }
echo "vLLM up $(date)"
# TASKS: a task is SET:PASSES and PASSES may hold "+" (tag+value), so split before each "+SET:"
IFS=' ' read -ra T <<< "$(echo "$TASKS" | sed -E 's/\+([a-z_0-9]+):/ \1:/g')"
for task in "${T[@]}"; do
  SET=${task%%:*}; PASSES=${task#*:}
  echo "==== $SET passes=$PASSES $(date +%T)"
  test -s $D/$SET.jsonl || { echo "!!!! no $D/$SET.jsonl"; continue; }
  $PY -u dataset_generation/data/final_v7/label.py --rows $D/$SET.jsonl --out $O/$SET.$MODEL$SFX.jsonl --url http://127.0.0.1:$PORT/v1 \
    --model $NAME --workers $SEQS --limit $LIMIT --passes $PASSES --shard $SHARD --prompt $PROMPT || echo "!!!! $SET FAILED"
  echo "$SET: $(wc -l < $O/$SET.$MODEL$SFX.jsonl) rows written"
done
date
