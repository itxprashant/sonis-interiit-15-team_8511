#!/bin/bash
# resources: 8 CPUs, 1 GPU, 64G RAM
# time limit: 00:30:00
# short_sense_pair: the phase-3 pick loaded from its saved weights, checked against the scores its runs wrote (chooser.py
# parity; dev-R tune only) and timed. Code: $W/rime_ssp. Debug queue (no GPU-hours charged).
#   submit -v PARTS=p3_ctxEMArHG_w_r1:proto+p3_pairM_w_r1:cls+...,OUT=$W/short_sense_pair/chooser/parity.json frontend/experiments/short_sense_pair/chooser.sh
# Variables: PARTS (RUN:HEAD joined by + or spaces, run dirs under $W/short_sense_pair/runs), LLM (E4B base, default $M/gemma-4-e4b-it),
#   OUT (parity: the report json; score: the output dir), STAGE (parity, default | score: the parts' and the shipped l2r
#   reader's scores on SET=evalv, the eval validation forms; L2R default $MURIL_DIR | runtime: the wired B or L12,
#   frontend/planner/sense_pair.py, from SENSE_PAIR (a sense folder, its manifest says which; default $W/short_sense_pair/weights,
#   L12 $W/short_sense_pair/weights_lora) on dev-R tune + evalv, OUT a jsonl;
#   then the planner's and the settings' tests | soup (phase 4b: PARTS' weights averaged into the run dir OUT) | teacher (phase
#   4b: PARTS' mix on the train rows of DATA and every row of XFER, OUT a jsonl; DATA default the span parts' GEMMA=T files) |
#   speed (phase 4c: fast.py, the wired B from SENSE_PAIR run by each of VARIANTS (default: all for the device) on dev-R
#   tune + evalv, OUT a json; CPU=1 hides the GPU) | pack (idea 5: pack.py, SENSE_PAIR packed into PACKED (default
#   $W/short_sense_pair/weights_packed), then both folders read on dev-R tune + evalv, OUT a json)).
#   SET (score: evalv, devr, devs joined by +).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -eo pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
RIME=${RIME:-$W/rime_ssp}; cd "$RIME" || exit 1
LLM=${LLM:-$M/gemma-4-e4b-it}; OUT=${OUT:-$W/short_sense_pair/chooser/parity.json}
case "${STAGE:-parity}" in runtime|speed|pack|stack) ;; *) : "${PARTS:?PARTS=RUN:HEAD ...}" ;; esac
DATA=${DATA:-$W/short_sense_pair/data/contraction_t.jsonl $W/short_sense_pair/data/gemma_t.jsonl}
cache_env inductor triton xdg tmp hf; mkdir -p "$(dirname "$OUT")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; echo "sha $(cat .synced_sha 2>/dev/null) out=$OUT"
specs=(); for p in ${PARTS//+/ }; do specs+=("$W/short_sense_pair/runs/$p"); done
if [ "${STAGE:-parity}" = runtime ]; then
  "$TORCH_PY" -u -m frontend.experiments.short_sense_pair.chooser runtime --weights "${SENSE_PAIR:-$W/short_sense_pair/weights}" \
      --out "$OUT" 2>&1 | grep -v Warning
  "$TORCH_PY" -m pytest -q -p no:cacheprovider frontend/planner/tests frontend/renderer/tests/test_settings.py \
      frontend/renderer/tests/test_xlit_modes.py 2>&1 | tail -15 || true
elif [ "${STAGE:-parity}" = stack ]; then
  "$TORCH_PY" -u -m frontend.experiments.short_sense_pair.chooser stack --weights "${SENSE_PAIR:?the LoRA folder}" \
      --out "$OUT" 2>&1 | grep -v Warning
elif [ "${STAGE:-parity}" = speed ]; then
  [ "${CPU:-0}" = 1 ] && export CUDA_VISIBLE_DEVICES=""
  "$TORCH_PY" -u -m frontend.experiments.short_sense_pair.fast check 2>&1 | grep -v Warning
  "$TORCH_PY" -u -m frontend.experiments.short_sense_pair.fast speed --weights "${SENSE_PAIR:-$W/short_sense_pair/weights}" \
      --out "$OUT" ${VARIANTS:+--variants ${VARIANTS//+/ }} ${LIMIT:+--limit $LIMIT} 2>&1 | grep -v Warning
elif [ "${STAGE:-parity}" = pack ]; then
  PACKED=${PACKED:-$W/short_sense_pair/weights_packed}
  [ -f "$PACKED/manifest.json" ] || "$TORCH_PY" -u -m frontend.experiments.short_sense_pair.pack pack \
      --weights "${SENSE_PAIR:-$W/short_sense_pair/weights}" --out "$PACKED" 2>&1 | grep -v Warning
  "$TORCH_PY" -u -m frontend.experiments.short_sense_pair.pack check --weights "${SENSE_PAIR:-$W/short_sense_pair/weights}" \
      --packed "$PACKED" --out "$OUT" 2>&1 | grep -v 'Warning\|Loading weights'
elif [ "${STAGE:-parity}" = soup ]; then
  "$TORCH_PY" -u -m frontend.experiments.short_sense_pair.chooser soup --parts "${specs[@]}" --out "$OUT" 2>&1 | grep -v Warning
elif [ "${STAGE:-parity}" = teacher ]; then
  "$TORCH_PY" -u -m frontend.experiments.short_sense_pair.chooser teacher --parts "${specs[@]}" --data $DATA \
      ${XFER:+--transfer $XFER} --out "$OUT" 2>&1 | grep -v Warning
elif [ "${STAGE:-parity}" = score ]; then
  SET=${SET:-evalv}
  "$TORCH_PY" -u -m frontend.experiments.short_sense_pair.chooser score --set ${SET//+/ } --parts "${specs[@]}" --llm "$LLM" \
      --l2r "${L2R:-$MURIL_DIR}" --out "$OUT" 2>&1 | grep -v Warning
else
  "$TORCH_PY" -u -m frontend.experiments.short_sense_pair.chooser parity --parts "${specs[@]}" --llm "$LLM" --out "$OUT" 2>&1 | grep -v Warning
fi
date
