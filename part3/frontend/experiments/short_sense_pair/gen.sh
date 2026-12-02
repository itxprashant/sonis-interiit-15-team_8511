#!/bin/bash
# resources: 16 CPUs, 1 GPU, 128G RAM
# time limit: 02:00:00
# short_sense_pair Phase 2 data (README.md): Gemma 4 31B (vLLM, schema-enforced JSON) writes the replies of gen.py's briefs.
# Code: $W/rime_ssp (CLUSTER_RIME=$W/rime_ssp shared/jobs/sync.sh). Output $OUT/gen_raw.jsonl is resumable (a rerun sends only
# the requests not answered). gemma.jsonl is built afterwards on the laptop (gen.py build: it reads the eval sets for the
# 8-gram filter), then copied to $W/short_sense_pair/data/.
#   smoke: submit -q debug -l walltime=00:30:00 -v SMOKE=1 frontend/experiments/short_sense_pair/gen.sh
#   full:  submit frontend/experiments/short_sense_pair/gen.sh
# Variables: OUT (default $W/short_sense_pair/gen, smoke: gen_smoke), SEQS (vLLM max-num-seqs, 128), WORKERS (client threads, 96),
#   REVERSE=1 (the requests last first: a second GPU from the other end, OUT=.../gen_b; build reads both raw files merged),
#   FIRST / COUNT (request numbers per meaning x pair x script, default 0 / 30; phase 4b's transfer set: FIRST=30,OUT=.../gen_x).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -eo pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
RIME=${RIME:-$W/rime_ssp}; cd "$RIME" || exit 1
OUT=${OUT:-$W/short_sense_pair/gen${SMOKE:+_smoke}}; SEQS=${SEQS:-128}; WORKERS=${WORKERS:-96}
cache_env vllm inductor triton xdg tmp hf; mkdir -p "$OUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8 GEMMA_SNAP
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
cuda_uuid_to_index
date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "sha $(cat .synced_sha 2>/dev/null) out=$OUT smoke=${SMOKE:-0}"
test -f "$GEMMA_SNAP/config.json" || { echo "!!!! no Gemma snapshot at $GEMMA_SNAP"; exit 1; }
"$TORCH_PY" -m frontend.experiments.short_sense_pair.gen requests --out "$OUT" ${FIRST:+--first $FIRST} ${COUNT:+--count $COUNT}

ARGS=$(ls "$VLLM_ENV"/lib/python3*/site-packages/vllm/engine/arg_utils.py 2>/dev/null | head -1 || true)
if [ -z "$ARGS" ]; then BACKEND=()
elif grep -q "structured_outputs_config" "$ARGS"; then BACKEND=(--structured-outputs-config '{"backend":"xgrammar"}')
else BACKEND=(--guided-decoding-backend xgrammar); fi
echo "vLLM $("$VLLM_ENV/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo '?'), backend flag: ${BACKEND[*]:-none}"
PORT=$((18700 + RANDOM % 500))
PATH="$VLLM_ENV/bin:$PATH" "$VLLM_ENV/bin/python" shared/jobs/serve_vllm.py serve "$GEMMA_SNAP" --host 127.0.0.1 --port $PORT \
  --served-model-name google/gemma-4-31B-it --dtype bfloat16 --tensor-parallel-size 1 --gpu-memory-utilization 0.92 \
  --max-model-len 16384 --max-num-seqs $SEQS --enable-prefix-caching --trust-remote-code "${BACKEND[@]}" \
  --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' > "$OUT/vllm_gen.log" 2>&1 &
SPID=$!; trap "kill $SPID 2>/dev/null || true" EXIT
vllm_wait $PORT 120 || { echo "!!!! vLLM did not start"; tail -40 "$OUT/vllm_gen.log"; exit 1; }
echo "server up $(date +%T)"
"$TORCH_PY" eval/jobs/check_schema.py http://127.0.0.1:$PORT/v1 || { echo "!!!! the server does not enforce the schema"; exit 1; }
LLM_URL=http://127.0.0.1:$PORT/v1 "$TORCH_PY" -u -m frontend.experiments.short_sense_pair.gen run --out "$OUT" \
  --workers "$WORKERS" ${SMOKE:+--limit 40} ${REVERSE:+--reverse}
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null || true
wc -l "$OUT"/gen_raw.jsonl "$OUT"/gen_errors.jsonl 2>/dev/null || true; date
