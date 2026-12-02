#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 04:00:00
# Serve Gemma 4 31B (fp8, one A100) and run the v6 steps in STEPS (joined by '+') (goal 2, docs/reports/tagger_v6_goal2.md):
#   write6     Gemma writes D2 attribute-cell + D3 look-alike replies (N briefs x 5)  -> $D/synth6_raw.jsonl
#   synthrows6 synth6_raw.jsonl -> rows_synth6.jsonl (dedup, train/dev by brief)
#   waitrows6  wait until rows_synth6.jsonl exists and is stable for 2 min (another job writes it)
#   label6     prompt v5a leaf labels on rows_synth6.jsonl (SHARD6=i/n)                -> $D/labels_synth6_<i>.jsonl
#   attr:S1.S2 attribute pass (tagging_v6/attr.py) on each set (sets joined by '.'; SHARD=i/n for the big sets):
#              val (v5a labels of validation, acceptance only) | v5dev | v5train | rule16 (gemma_v1_rule16) | synth6 (SHARD6's labels_synth6_<i>)
#              -> $D/attrs_<set>[_i].jsonl
# Code is synced to $W/rime by shared/jobs/sync.sh. submit -v STEPS=write6+synthrows6,N=6000 (or STEPS=attr:val.v5train+waitrows6+label6+attr:synth6,SHARD=1/5,SHARD6=1/6) dataset_generation/data/tagging_v6/jobs/gemma.sh
# Site values (W, VLLM_ENV, TORCH_PY, GEMMA_SNAP) come from cluster.env; submit from the repo root (docs/cluster/cluster.md).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
D=$W/tagger_v6/data; L=$W/tagger_v6/logs; D5=$W/tagger_v5/data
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
PORT=$((18900 + RANDOM % 500)); TAGX=${JOB_ID%%.*}; SHARDTAG=${SHARD:+_${SHARD%%/*}}; SH6TAG=${SHARD6:+_${SHARD6%%/*}}
python shared/jobs/serve_vllm.py serve $GEMMA_SNAP --host 127.0.0.1 --port $PORT --served-model-name google/gemma-4-31B-it \
  --dtype bfloat16 --quantization $QUANT --gpu-memory-utilization 0.92 --max-model-len $MAXLEN --max-num-seqs $SEQS --enable-prefix-caching \
  --trust-remote-code --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' > $L/vllm_$TAGX.log 2>&1 &
SPID=$!; trap "kill $SPID 2>/dev/null" EXIT
vllm_wait $PORT 120 || { echo "!!!! vLLM did not start"; tail -30 $L/vllm_$TAGX.log; exit 1; }
echo "vLLM up $(date)"
U=http://127.0.0.1:$PORT/v1
for st in ${STEPS//+/ }; do
  echo "==== $st $(date +%T)"
  SETS=${st#*:}
  case ${st%%:*} in
    write6) $PY -u -m dataset_generation.data.tagging_v6.write --n $N --out $D/synth6_raw.jsonl --url $U --workers $SEQS ;;
    synthrows6) $PY -u -m dataset_generation.data.tagging_v5.rows synth --raw $D/synth6_raw.jsonl --out $D/rows_synth6.jsonl ;;
    waitrows6) until [ -s $D/rows_synth6.jsonl ] && [ $(( $(date +%s) - $(stat -c %Y $D/rows_synth6.jsonl) )) -gt 120 ]; do sleep 30; done; wc -l $D/rows_synth6.jsonl ;;
    label6) $PY -u dataset_generation/data/gemma_labels/tag.py --prompt dataset_generation/data/tagging_v5/prompt.py \
              --rows $D/rows_synth6.jsonl --out $D/labels_synth6${SH6TAG}.jsonl --url $U --shard ${SHARD6:-0/1} --limit ${LIMIT:-0} \
              --workers $SEQS --splits train,dev ;;
    attr) for S in ${SETS//./ }; do
            SH=${SHARD:-0/1}; ST=$SHARDTAG
            case $S in
              val) IN=$D5/labels_val.jsonl; SH=0/1; ST= ;;
              v5train) IN=$D5/v5_train.jsonl ;;
              v5dev) IN=$D5/v5_dev.jsonl; SH=0/1; ST= ;;
              rule16) IN=$D5/gemma_v1_rule16.jsonl ;;
              synth6) IN=$D/labels_synth6${SH6TAG}.jsonl; SH=0/1; ST=$SH6TAG ;;
              *) echo "!!!! unknown attr set $S"; continue ;;
            esac
            $PY -u dataset_generation/data/tagging_v6/attr.py --rows $IN --out $D/attrs_${S}${ST}.jsonl --url $U --shard $SH \
              --limit ${LIMIT:-0} --workers $SEQS || echo "!!!! attr $S FAILED"
          done ;;
    *) echo "!!!! unknown step $st" ;;
  esac || echo "!!!! step $st FAILED"
done
date
