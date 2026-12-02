#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 03:00:00
# Gemma spellings (hi / ta) for gazetteer entries without a Wikidata label (dataset_generation/data/final_v7/spell_names.py): serve Gemma 4 31B-it
# (fp8) with vLLM and fill a gazetteer folder. IN / OUT are folders under $W/final_v7 (default gazetteer_wl -> gazetteer_wl_gemma).
#   smoke: submit -q debug -l walltime=00:30:00 -v IN=gazetteer_wl,OUT=gazetteer_wl_gemma_smoke,LIMIT=300,HELDOUT=100 dataset_generation/data/final_v7/jobs/spell_names.sh
#   full:  submit -v IN=gazetteer_wl,OUT=gazetteer_wl_gemma dataset_generation/data/final_v7/jobs/spell_names.sh
#   sharded: submit -v IN=gazetteer_wd,OUT=gazetteer_wd_gemma,PHASE=gen,SHARD=0/4 ... (one job per shard, writes OUT/_work only), then
#            submit -v IN=...,OUT=...,PHASE=merge (no vLLM started) writes the folder, heldout files and SOURCES.md
#   another folder: -v IN=gazetteer_v2,OUT=gazetteer_v2_gemma     (rerun on the same OUT resumes: answers are kept in OUT/_work, delete it after)
#   priority slice: -v ...,TOP=20000 asks only the 20000 most-linked empty entries of each file (a later run without TOP reuses OUT/_work)
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
IN=${IN:-gazetteer_wl}; OUT=${OUT:-gazetteer_wl_gemma}; LIMIT=${LIMIT:-0}; TOP=${TOP:-0}; HELDOUT=${HELDOUT:-30000}; PHASE=${PHASE:-all}; SHARD=${SHARD:-0/1}; SEQS=${SEQS:-64}; BATCH=${BATCH:-25}; MAXLEN=${MAXLEN:-8192}
L=$W/final_v7/logs; RIME=${RIME:-$W/rime_v5r}; cd "$RIME" || exit 1
PY=${PY:-$TORCH_PY}
SNAP=$GEMMA_SNAP; NAME=google/gemma-4-31B-it; MM='{"image":0,"audio":0,"video":0}'; Q="--quantization fp8"
cache_env; mkdir -p $L
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$RIME
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
umask 077
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
cuda_uuid_to_index
date; hostname; nvidia-smi -L; echo "sha $(cat .synced_sha 2>/dev/null) IN=$IN OUT=$OUT LIMIT=$LIMIT TOP=$TOP HELDOUT=$HELDOUT PHASE=$PHASE SHARD=$SHARD"
test -f "$SNAP/config.json" || { echo "FAIL: no model at $SNAP"; exit 1; }
test -d "$W/final_v7/$IN" || { echo "FAIL: no input folder $W/final_v7/$IN"; exit 1; }
if [ "$PHASE" = merge ]; then
  $PY -u -m dataset_generation.data.final_v7.spell_names run --in $W/final_v7/$IN --out $W/final_v7/$OUT --model $NAME --snap "$SNAP" --batch $BATCH --heldout-max $HELDOUT --limit $LIMIT --top $TOP --phase merge
  chmod -R o-rwx $W/final_v7/$OUT 2>/dev/null; ls -la $W/final_v7/$OUT | head -50; date; exit 0
fi
PORT=$((19400 + RANDOM % 500)); TAGX=${JOB_ID%%.*}
PATH="$VLLM_ENV/bin:$PATH" "$VLLM_ENV/bin/python" shared/jobs/serve_vllm.py serve "$SNAP" --host 127.0.0.1 --port $PORT \
  --served-model-name $NAME --dtype bfloat16 $Q --gpu-memory-utilization 0.92 --max-model-len $MAXLEN --max-num-seqs $SEQS \
  --enable-prefix-caching --trust-remote-code --limit-mm-per-prompt "$MM" > $L/vllm_spell_$TAGX.log 2>&1 &
SPID=$!; trap "kill $SPID 2>/dev/null" EXIT
vllm_wait $PORT 150 $SPID || { echo "FAIL: vLLM did not start"; tail -60 $L/vllm_spell_$TAGX.log; exit 1; }
echo "vLLM up $(date)"
$PY -u -m dataset_generation.data.final_v7.spell_names run --in $W/final_v7/$IN --out $W/final_v7/$OUT --url http://127.0.0.1:$PORT/v1 \
  --model $NAME --snap "$SNAP" --workers $SEQS --batch $BATCH --heldout-max $HELDOUT --limit $LIMIT --top $TOP --phase $PHASE --shard $SHARD || echo "!!!! spell_names FAILED"
chmod -R o-rwx $W/final_v7/$OUT $L/vllm_spell_$TAGX.log 2>/dev/null
ls -la $W/final_v7/$OUT | head -50
date
