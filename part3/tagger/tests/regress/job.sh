#!/bin/bash
# resources: 8 CPUs, 1 GPU, 64G RAM
# time limit: 00:40:00
# The tagger regression suite (tagger/tests/regress/README.md) on one tagger: tags the 329 probe replies, then the shipped frontend
# (planner + renderer) on the same tagger. Writes $W/regress/$TAG/{report.md,results.jsonl[,compare.md]}. Never submit without a debug smoke first.
#   smoke:  submit -q debug -l walltime=00:20:00 -v TAG=B_s4_smoke tagger/tests/regress/job.sh
#   B_s4:   submit -v TAG=B_s4 tagger/tests/regress/job.sh                       (the baseline; run it first, it must fail the misses)
#   retrain: submit -v TAGGER=$W/final_v7/runs/C_s4/ckpt_30000.pt,TAG=C_s4 tagger/tests/regress/job.sh     (compares to $W/regress/B_s4 when it exists)
# Variables: TAGGER (a final_v7 ckpt_<step>.pt or run folder; default the shipped B_s4 step 30000), TAG (output name, default the run folder's name),
# BASE (baseline results.jsonl for the gate, default $W/regress/B_s4/results.jsonl), RIME (code dir, default the dir submit ran from),
# RIME_FALLBACK=off (skip the E4B fallback; on by default, as shipped). Site values (W, M, TORCH_PY, MURIL_DIR, XLIT_MODEL_DIR) come
# from cluster.env; submit from the repo root (docs/cluster/cluster.md). Nothing leaves the cluster.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
RIME=${RIME:-$CLUSTER_ROOT}; cd "$RIME" || exit 1
TAGGER=${TAGGER:-$W/final_v7/runs/tagger_lora_large_r64/ckpt_adapter.pt}                            # the shipped tagger's training checkpoint (the export, weights/tagger_lora_large/, holds the same tensors)
if [ -z "${TAG:-}" ]; then d=$(dirname "$TAGGER"); TAG=$(basename "$d"); [ -d "$TAGGER" ] && TAG=$(basename "$TAGGER"); fi
OUT=$W/regress/$TAG; BASE=${BASE:-$W/regress/B_s4_now/results.jsonl}
{ test -f "$TAGGER" || test -d "$TAGGER"; } || { echo "!!!! no tagger at $TAGGER"; exit 1; }
cache_env inductor triton xdg tmp hf mpl; mkdir -p "$OUT" "$W/logs"
export ENCODER=${ENCODER:-$MURIL_DIR} MLM=${MLM:-$MURIL_DIR} XLIT_DIR=${XLIT_DIR:-$XLIT_MODEL_DIR}
export FB_LLM=${FB_LLM:-$M/gemma-4-e4b-it}                                       # the parse-only fallback, on by default as in holy.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTHONPATH=$RIME
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module load cuda/13.0 2>/dev/null || true
[ "${RIME_FALLBACK:-on}" = off ] || test -f "$FB_LLM/config.json" || { echo "!!!! no fallback model at $FB_LLM (RIME_FALLBACK=off runs without it)"; exit 1; }
$TORCH_PY -c "import torch, transformers; from frontend.common.reading import namespace; namespace()" >/dev/null || { echo "!!!! preflight: $TORCH_PY cannot import torch / transformers / frontend"; exit 1; }
date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader
echo "sha $(cat .synced_sha 2>/dev/null) tagger=$TAGGER out=$OUT base=$BASE"
CMP=(); if [ -f "$BASE" ] && [ "$(realpath "$BASE")" != "$(realpath -m "$OUT/results.jsonl")" ]; then CMP=(--compare "$BASE"); fi
$TORCH_PY -u -m tagger.tests.regress.run --tagger "$TAGGER" --frontend --out "$OUT" "${CMP[@]}" 2>&1 | grep -v Warning | tee "$OUT/log.txt"
rc=${PIPESTATUS[0]}; date; echo "exit $rc"; exit $rc
