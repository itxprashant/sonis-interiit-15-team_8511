#!/bin/bash
# resources: 16 CPUs, 1 GPU, 128G RAM
# time limit: 03:00:00
# The LLM judge on a finished holy-bench run (eval/runner/judge.py): copy its texts into a new folder, serve Gemma 4 31B with
# vLLM and the xgrammar backend, prove the schema is enforced, judge every text, free the GPU, then score (llm_* columns,
# REPORT section 10). Runs the code it was submit'd from (jobs/run.sh syncs it). Every judge call is cached: a rerun resumes.
#   smoke:  jobs/run.sh judge-smoke      (debug queue, N_ITEMS=1 per pair x slice, judge + score)
#   full:   jobs/run.sh judge            (standard queue)
# JUDGE_VERSION=v1|v2 (default v1), SPLIT=test|validation (default test); pass with: submit -v SRC=..,JUDGE_VERSION=v2,SPLIT=validation
# SRC = the run to judge ($W/holy_out/$SRC, default v7_rules); output $W/holy_out/${SRC}_judge (v2: _judge_v2; smoke: ..._smoke).
#   SRC may be '+'-joined runs of one SET/SPLIT: one server judges them one after another (TAG / OUT_DIR then unset).
#   SEED = a judged folder under $W/holy_out whose llm_cache_judge.jsonl starts each new output folder's cache: calls are
#   keyed by their request, so a text the run shares with the seed's run is not judged again (ablation arms of a headline).
# Site values (W, TORCH_PY, VLLM_ENV, GEMMA_SNAP) come from cluster.env; submit from the repo root (docs/cluster/cluster.md).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -eo pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
cd "${RIME:-$CLUSTER_ROOT}"                                                        # the code submit was run from
SRC=${SRC:-v7_rules}; SEQS=${SEQS:-128}; export JUDGE_WORKERS=${JUDGE_WORKERS:-96}
export JUDGE_VERSION=${JUDGE_VERSION:-v1}                                      # v2: out_of_pair span verdict, reply same|misread|rewritten
IFS=+ read -ra SRCS <<< "$SRC"
if [ ${#SRCS[@]} -gt 1 ] && [ -n "${TAG:-}${OUT_DIR:-}" ]; then echo "!!!! TAG / OUT_DIR name one run, SRC has ${#SRCS[@]}"; exit 1; fi
SUFFIX=_judge; [ "$JUDGE_VERSION" = "v2" ] && SUFFIX=_judge_v2
if [ "${SMOKE:-0}" = "1" ]; then export N_ITEMS=${N_ITEMS:-1}; fi
OUT0=${OUT_DIR:-}; unset OUT_DIR
out_of() { local t=${TAG:-$1$SUFFIX}; [ "${SMOKE:-0}" = "1" ] && t=${t}_smoke; echo "${OUT0:-$W/holy_out/$t}"; }
export SET=${SET:-clean} SPLIT=${SPLIT:-test}
cache_env vllm inductor triton xdg tmp hf; mkdir -p $W/logs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
cuda_uuid_to_index                                                             # batch gives UUIDs; vLLM wants indices
date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "sha $(cat .synced_sha 2>/dev/null) JUDGE_VERSION=$JUDGE_VERSION SET=$SET SPLIT=$SPLIT SRC=$SRC SEED=${SEED:-none} N_ITEMS=${N_ITEMS:-all}"

for s in "${SRCS[@]}"; do
  S=$W/holy_out/$s; O=$(out_of "$s")                                           # the run's texts; audio stays there (no wav/ copy)
  test -f "$S/items.json" || { echo "!!!! no run at $S"; exit 1; }
  mkdir -p "$O"; echo "$s -> $O"
  for f in "$S"/items.json "$S"/trace_*.jsonl "$S"/meta_*.json "$S"/labels_tagger.json "$S"/asr_*.json "$S"/tts.json; do
    if [ -f "$f" ] && [ ! -e "$O/$(basename "$f")" ]; then cp "$f" "$O"/; fi    # never over a file already judged / scored here
  done
  if [ -n "${SEED:-}" ] && [ ! -e "$O/llm_cache_judge.jsonl" ]; then
    if [ -f "$W/holy_out/$SEED/llm_cache_judge.jsonl" ]; then cp "$W/holy_out/$SEED/llm_cache_judge.jsonl" "$O/"
    else echo "!!!! no cache in $W/holy_out/$SEED: $s is judged from scratch"; fi
  fi
done
test -f "$GEMMA_SNAP/config.json" || { echo "!!!! no Gemma snapshot at $GEMMA_SNAP"; exit 1; }
"$TORCH_PY" -c "import pandas, rapidfuzz; from frontend.common.reading import namespace; namespace()" >/dev/null || { echo "!!!! preflight: $TORCH_PY"; exit 1; }

# the structured-outputs flag moved between vLLM versions: read it from the installed vLLM, no import
ARGS=$(ls "$VLLM_ENV"/lib/python3*/site-packages/vllm/engine/arg_utils.py 2>/dev/null | head -1 || true)
if [ -z "$ARGS" ]; then BACKEND=(); echo "!!!! no vllm/engine/arg_utils.py: the server's default backend (check_schema.py still guards)"
elif grep -q "structured_outputs_config" "$ARGS"; then BACKEND=(--structured-outputs-config '{"backend":"xgrammar"}')
else BACKEND=(--guided-decoding-backend xgrammar); fi
echo "vLLM $("$VLLM_ENV/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo '?'), backend flag: ${BACKEND[*]:-none}"

PORT=$((18700 + RANDOM % 500))
PATH="$VLLM_ENV/bin:$PATH" "$VLLM_ENV/bin/python" shared/jobs/serve_vllm.py serve "$GEMMA_SNAP" --host 127.0.0.1 --port $PORT \
  --served-model-name google/gemma-4-31B-it --dtype bfloat16 --tensor-parallel-size 1 --gpu-memory-utilization 0.92 \
  --max-model-len 16384 --max-num-seqs $SEQS --enable-prefix-caching --trust-remote-code "${BACKEND[@]}" \
  --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' > "$(out_of "${SRCS[0]}")/vllm_judge.log" 2>&1 &
SPID=$!; trap "kill $SPID 2>/dev/null || true" EXIT                        # a failing kill at exit must not fail the job
vllm_wait $PORT 120 || { echo "!!!! vLLM did not start"; tail -40 "$(out_of "${SRCS[0]}")/vllm_judge.log"; exit 1; }
echo "judge server up $(date +%T)"
"$TORCH_PY" eval/jobs/check_schema.py http://127.0.0.1:$PORT/v1 || { echo "!!!! the server does not enforce the schema"; exit 1; }

export JUDGE_URL=http://127.0.0.1:$PORT/v1
FAILED=()                                                                      # one run failing does not stop the others
guard() { grep -qs '"voice_guard": true' "$W/holy_out/$1"/meta_*.json && echo 1 || echo "${VOICE_GUARD:-0}"; }   # a guarded run: judge what the voice was given
for s in "${SRCS[@]}"; do
  export OUT_DIR=$(out_of "$s")
  echo "==== judge $s VOICE_GUARD=$(guard "$s") $(date +%T)"
  VOICE_GUARD=$(guard "$s") "$TORCH_PY" -u -m eval.runner.bench judge 2>&1 | tee -a "$OUT_DIR/log_judge.txt" || FAILED+=("$s")
done
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null || true
for s in "${SRCS[@]}"; do
  [[ " ${FAILED[*]} " == *" $s "* ]] && continue
  export OUT_DIR=$(out_of "$s")
  echo "==== score $s $(date +%T)"
  VOICE_GUARD=$(guard "$s") "$TORCH_PY" -u -m eval.runner.bench score 2>&1 | tee -a "$OUT_DIR/log_score.txt" || FAILED+=("$s")
done
echo "failed runs: ${FAILED[*]:-none}"; date
[ ${#FAILED[@]} -eq 0 ]
