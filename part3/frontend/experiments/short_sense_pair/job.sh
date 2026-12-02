#!/bin/bash
# resources: 16 CPUs, 1 GPU, 64G RAM
# time limit: 01:00:00
# short_sense_pair pair_ft: MuRIL fine-tuned on [CLS] reply [SEP] candidate reply [SEP] (README.md). The log dir must exist before submit.
# Code: synced to $W/rime_ssp (CLUSTER_RIME=$W/rime_ssp shared/jobs/sync.sh); data: $W/short_sense_pair/data/contraction.jsonl.
#   smoke: submit -q debug -l walltime=00:20:00 -v SMOKE=1 frontend/experiments/short_sense_pair/job.sh
#   full:  submit frontend/experiments/short_sense_pair/job.sh
# Variables: MODE (all | finetune | encode), ENC (encode dir), OUT (run dir), EPOCHS (3), LR (2e-5), BATCH (16 forms), SMOKE=1,
#   SAVE=1 (write the best cos-head model to $OUT/best_cos), RIME (code dir, default $W/rime_ssp),
#   DATA (space-separated contraction-format files), RUN (data-order / init index, 0 = the first runs), EMA (decay, e.g. 0.999),
#   ARCH (pair | gloss | span), POOL (span arch: span | cls | span+cls), MASKF=1 (span arch: form masked), MARK=1 (quotes around
#   the form), HEAD_LR, MODEL (default $MURIL_DIR; TAGGER=1 = the final_v7 tagger's encoder, tagger:<ckpt>@$MURIL_DIR).
#   GEMMA=1 (DATA plus the Gemma set $W/short_sense_pair/data/gemma.jsonl: arm HG) or GEMMA=only (the Gemma set alone: arm G).
#   KD (distillation weight, 0-1) with TEACHER (default $W/short_sense_pair/teacher31B/scores_llm_train.jsonl, llm.sh VLLM=1 SPLITS=train,val),
#   KD_TEMP (the soft target's temperature, default 1), XFER (a contraction-format file whose every row trains on TEACHER alone:
#   phase 4b's transfer set; TEACHER must score its rows: chooser.sh STAGE=teacher).
#   LORA_TOP (phase 5: MuRIL frozen, LoRA adapters on its top N layers), LORA_R (their rank, default 16).
#   THREADS (CPU threads, default 8; multi.sh runs several of these jobs on one GPU with fewer).
#   weights rerun: submit -v MODE=finetune,SAVE=1,OUT=$W/short_sense_pair/runs/pair_ft_save frontend/experiments/short_sense_pair/job.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
RIME=${RIME:-$W/rime_ssp}; cd "$RIME" || exit 1
DATA=${DATA:-$W/short_sense_pair/data/contraction.jsonl}
case "${GEMMA:-}" in 1) DATA="$DATA $W/short_sense_pair/data/gemma.jsonl";; only) DATA=$W/short_sense_pair/data/gemma.jsonl;;
  T) DATA="$W/short_sense_pair/data/contraction_t.jsonl $W/short_sense_pair/data/gemma_t.jsonl";; esac
OUT=${OUT:-$W/short_sense_pair/runs/pair_ft${SMOKE:+_smoke}}; TEACHER=${TEACHER:-$W/short_sense_pair/teacher31B/scores_llm_train.jsonl}
cache_env inductor triton xdg tmp hf; mkdir -p "$OUT"
source /etc/profile.d/modules.sh 2>/dev/null || true
module load cuda/13.0 2>/dev/null || true
source $CONDA_SH
conda activate $CONDA_MAIN_ENV
source $TRAINER_VENV/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${THREADS:-8} PYTHONPATH=$RIME
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; echo "sha $(cat .synced_sha 2>/dev/null) out=$OUT"
rc=0
if [ "${MODE:-all}" != encode ]; then
  echo "==== finetune $(date +%T)"
  MODEL=${MODEL:-$MURIL_DIR}; [ -n "$TAGGER" ] && MODEL="tagger:$W/final_v7/runs/B_s4/ckpt_30000.pt@$MURIL_DIR"
  python -u -m frontend.experiments.short_sense_pair.finetune --data $DATA --model "$MODEL" --out "$OUT" \
      ${EPOCHS:+--epochs $EPOCHS} ${LR:+--lr $LR} ${BATCH:+--batch $BATCH} ${SMOKE:+--smoke} ${SAVE:+--save} \
      ${RUN:+--run $RUN} ${EMA:+--ema $EMA} ${ARCH:+--arch $ARCH} ${POOL:+--pool $POOL} ${MASKF:+--mask-form} \
      ${MARK:+--mark} ${HEAD_LR:+--head-lr $HEAD_LR} ${KD:+--kd $KD --teacher $TEACHER} \
      ${KD_TEMP:+--kd-temp $KD_TEMP} ${XFER:+--transfer $XFER} ${LORA_TOP:+--lora-top $LORA_TOP} \
      ${LORA_R:+--lora-r $LORA_R} 2>&1 | grep -v Warning
  rc=${PIPESTATUS[0]}; [ $rc -ne 0 ] && echo "!!!! finetune FAILED rc=$rc"
fi
if [ "${MODE:-all}" != finetune ]; then           # frozen MuRIL vectors, zero-shot scores and l2r for the probe and the report
  echo "==== encode $(date +%T)"
  ENC=${ENC:-$W/short_sense_pair/enc${SMOKE:+_smoke}}; mkdir -p "$ENC"
  python -u -m frontend.experiments.short_sense_pair.encode --sets devr,val,devs,train --data "$DATA" --model "$MURIL_DIR" \
      --device cuda --out "$ENC" ${SMOKE:+--limit 24} 2>&1 | grep -v Warning
  r2=${PIPESTATUS[0]}; [ $r2 -ne 0 ] && { echo "!!!! encode FAILED rc=$r2"; rc=$r2; }
fi
ls -la "$OUT"; date
exit $rc
