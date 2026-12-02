#!/bin/bash
# resources: 8 CPUs, 1 GPU, 64G RAM
# time limit: 00:45:00
# short_sense_pair phase 3 reference: an LLM chooses the meaning, prompted (llm_choose.py). Code: $W/rime_ssp.
#   smoke: submit -q debug -l walltime=00:20:00 -v SMOKE=1 frontend/experiments/short_sense_pair/llm.sh
#   full:  submit frontend/experiments/short_sense_pair/llm.sh
# Variables: LLM (model dir, default $M/gemma-4-e4b-it = the fallback's model), OUT (default $W/short_sense_pair/runs/p3_llmE4B_r1),
#   DATA (contraction-format files for val).
# FT=1: llm_ft.py (LoRA fine-tune; OUT default runs/p3_llmft_r$RUN) with RUN (1), EPOCHS, LR, RANK, SAVE=1, GEMMA=1|only (as job.sh).
#   submit -l walltime=01:00:00 -v FT=1,RUN=1 frontend/experiments/short_sense_pair/llm.sh
# VLLM=1: llm_vllm.py, Gemma 4 31B ($GEMMA_SNAP) prompted through a local vLLM server (OUT default runs/p3_llm31B_r1).
#   submit -l walltime=00:45:00 -v VLLM=1 frontend/experiments/short_sense_pair/llm.sh
#   SPLITS=train,val (with GEMMA=1, OUT=$W/short_sense_pair/teacher31B): the distillation teacher's soft labels.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -eo pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
RIME=${RIME:-$W/rime_ssp}; cd "$RIME" || exit 1
LLM=${LLM:-$M/gemma-4-e4b-it}; DATA=${DATA:-$W/short_sense_pair/data/contraction.jsonl}
case "${GEMMA:-}" in 1) DATA="$DATA $W/short_sense_pair/data/gemma.jsonl";; only) DATA=$W/short_sense_pair/data/gemma.jsonl;;
  T) DATA="$W/short_sense_pair/data/contraction_t.jsonl $W/short_sense_pair/data/gemma_t.jsonl";; esac
if [ -n "$VLLM" ]; then OUT=${OUT:-$W/short_sense_pair/runs/p3_llm31B${SMOKE:+_smoke}_r1}
elif [ -n "$FT" ]; then OUT=${OUT:-$W/short_sense_pair/runs/p3_llmft${SMOKE:+_smoke}_r${RUN:-1}}; else
OUT=${OUT:-$W/short_sense_pair/runs/p3_llmE4B${SMOKE:+_smoke}_r1}; fi
cache_env vllm inductor triton xdg tmp hf; mkdir -p "$OUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8 GEMMA_SNAP
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; echo "sha $(cat .synced_sha 2>/dev/null) llm=$LLM out=$OUT"
if [ -n "$VLLM" ]; then
  for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
  cuda_uuid_to_index
  test -f "$GEMMA_SNAP/config.json" || { echo "!!!! no Gemma snapshot at $GEMMA_SNAP"; exit 1; }
  PORT=$((18700 + RANDOM % 500))
  PATH="$VLLM_ENV/bin:$PATH" "$VLLM_ENV/bin/python" shared/jobs/serve_vllm.py serve "$GEMMA_SNAP" --host 127.0.0.1 --port $PORT \
    --served-model-name google/gemma-4-31B-it --dtype bfloat16 --tensor-parallel-size 1 --gpu-memory-utilization 0.92 \
    --max-model-len 8192 --max-num-seqs 128 --enable-prefix-caching --trust-remote-code \
    --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' > "$OUT/vllm.log" 2>&1 &
  SPID=$!; trap "kill $SPID 2>/dev/null || true" EXIT
  vllm_wait $PORT 120 || { echo "!!!! vLLM did not start"; tail -40 "$OUT/vllm.log"; exit 1; }
  echo "server up $(date +%T)"
  LLM_URL=http://127.0.0.1:$PORT/v1 "$TORCH_PY" -u -m frontend.experiments.short_sense_pair.llm_vllm --data $DATA --out "$OUT" \
    ${SMOKE:+--limit 20} ${SPLITS:+--splits $SPLITS}
  kill $SPID 2>/dev/null; wait $SPID 2>/dev/null || true
elif [ -n "$FT" ]; then
  "$TORCH_PY" -u -m frontend.experiments.short_sense_pair.llm_ft --model "$LLM" --data $DATA --out "$OUT" --run "${RUN:-1}" \
    ${EPOCHS:+--epochs $EPOCHS} ${LR:+--lr $LR} ${RANK:+--rank $RANK} ${SMOKE:+--smoke} ${SAVE:+--save} 2>&1 | grep -v Warning
else
  "$TORCH_PY" -u -m frontend.experiments.short_sense_pair.llm_choose --model "$LLM" --data $DATA --out "$OUT" ${SMOKE:+--limit 20} 2>&1 | grep -v Warning
fi
ls -la "$OUT"; date
