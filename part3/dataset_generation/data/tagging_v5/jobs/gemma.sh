#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 04:00:00
# Serve Gemma 4 31B (fp8, one A100) and run the gemma_v5 steps in STEPS (joined by '+'):
#   write  Gemma writes synthetic replies   (N briefs x 5)       -> $D/synth_raw.jsonl
#   synthrows  synth_raw.jsonl -> rows_synth.jsonl (dedup, train/dev by brief)
#   waitrows  wait until rows_synth.jsonl exists and its size is stable for 2 min (another job writes it)
#   label  Gemma labels rows_<set>.jsonl with prompt v5a (LABEL_SETS=val,v1sub; SHARD=i/n) -> $D/labels_<set>[_i].jsonl
# Code is synced to $W/rime by shared/jobs/sync.sh. submit -v STEPS=write,N=12000 dataset_generation/data/tagging_v5/jobs/gemma.sh
# Site values (W, VLLM_ENV, TORCH_PY, GEMMA_SNAP) come from cluster.env; submit from the repo root (docs/cluster/cluster.md).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
D=$W/tagger_v5/data; L=$W/tagger_v5/logs
cd "$W/rime"
PY=${PY:-$TORCH_PY}   # client: python 3.13 (shared/ needs StrEnum; the vLLM env is 3.10)
STEPS=${STEPS:-write}; N=${N:-200}; SEQS=${SEQS:-256}; MAXLEN=${MAXLEN:-16384}; QUANT=${QUANT:-fp8}
cache_env; mkdir -p $D $L
export PATH=$VLLM_ENV/bin:$PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$W/rime
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
cuda_uuid_to_index
date; hostname; nvidia-smi -L; echo "sha $(cat .synced_sha 2>/dev/null) STEPS=$STEPS N=$N"
PORT=$((18900 + RANDOM % 500)); TAGX=${JOB_ID%%.*}; SHARDTAG=${SHARD:+_${SHARD%%/*}}
python shared/jobs/serve_vllm.py serve $GEMMA_SNAP --host 127.0.0.1 --port $PORT --served-model-name google/gemma-4-31B-it \
  --dtype bfloat16 --quantization $QUANT --gpu-memory-utilization 0.92 --max-model-len $MAXLEN --max-num-seqs $SEQS --enable-prefix-caching \
  --trust-remote-code --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' > $L/vllm_$TAGX.log 2>&1 &
SPID=$!; trap "kill $SPID 2>/dev/null" EXIT
vllm_wait $PORT 120 || { echo "!!!! vLLM did not start"; tail -30 $L/vllm_$TAGX.log; exit 1; }
echo "vLLM up $(date)"
U=http://127.0.0.1:$PORT/v1
for st in ${STEPS//+/ }; do
  echo "==== $st $(date +%T)"
  case $st in
    write) $PY -u -m dataset_generation.data.tagging_v5.write --n $N --out $D/synth_raw.jsonl --url $U --workers $SEQS ;;
    waitrows) until [ -s $D/rows_synth.jsonl ] && [ $(( $(date +%s) - $(stat -c %Y $D/rows_synth.jsonl) )) -gt 120 ]; do sleep 30; done; wc -l $D/rows_synth.jsonl ;;
    synthrows) $PY -u -m dataset_generation.data.tagging_v5.rows synth --raw $D/synth_raw.jsonl --out $D/rows_synth.jsonl ;;
    label) LS=${LABEL_SETS//+/ }; for R in ${LS//,/ }; do        # LABEL_SETS=val+v1sub: rows_<set>.jsonl -> labels_<set>[_shard].jsonl
             SH=${SHARD:-0/1}; ST=$SHARDTAG; [ "$R" = val ] && { SH=0/1; ST=; }     # validation is never sharded
             $PY -u dataset_generation/data/gemma_labels/tag.py --prompt dataset_generation/data/tagging_v5/prompt.py \
               --rows $D/rows_$R.jsonl --out $D/labels_${R}${ST}.jsonl --url $U --shard $SH --limit ${LIMIT:-0} \
               --workers $SEQS --splits train,dev,validation || echo "!!!! label $R FAILED"
           done ;;
    *) echo "!!!! unknown step $st" ;;
  esac || echo "!!!! step $st FAILED"
done
date
