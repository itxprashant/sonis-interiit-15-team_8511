#!/bin/bash
# resources: 16 CPUs, 1 GPU, 160G RAM
# time limit: 08:00:00
# Several final_v7 trainings at once on ONE GPU (when GPUs are scarce: a tagger run leaves most of an A100 idle).
#   SPEC  a file, one run per line: space-separated VAR=value (OUT, SEED, LR_ENC, LR_HEAD, ENCODER, LORA, LORA_ALPHA, INIT_LORA, LORA_NORMS=1, TEACHER, KD, KD_T, SUBSET, STEPS, INIT, CKPT_EVERY, RESUME ...)
#   TRAIN, DEV, VARIANT (B), RIME: shared by every run (a line may override them). Each run logs to OUT/multi.log; the job fails if any run fails.
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || exit 1
: "${SPEC:?SPEC=<file of runs>}"
RIME=${RIME:-$CLUSTER_ROOT}; cd "$RIME" || exit 1
cache_env inductor triton xdg tmp hf mpl
source /etc/profile.d/modules.sh 2>/dev/null || true; module load cuda/13.0 2>/dev/null || true
source $CONDA_SH; conda activate $CONDA_MAIN_ENV; source $TRAINER_VENV/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=$RIME OMP_NUM_THREADS=2
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo "sha $(cat .synced_sha 2>/dev/null) spec=$SPEC"
pids=(); outs=()
while read -r line; do
  [ -z "$line" ] && continue; [[ $line == \#* ]] && continue
  (
    VARIANT=${VARIANT:-B}; SEED=4; STEPS=30000; LORA=""; LORA_ALPHA=""; INIT_LORA=""; LORA_NORMS=""; TEACHER=""; KD=""; KD_T=""; LR_HEAD=""; SUBSET=""; INIT=""; LR_ENC=""; CKPT_EVERY=""; RESUME=""; ENCODER=${ENCODER:-$MURIL_DIR}
    eval "export $line"; mkdir -p "$OUT"
    echo "start $(date +%T) $line"
    python -u -m tagger.experiments.final_v7.train --variant $VARIANT --seed $SEED --steps $STEPS --train "${TRAIN//+/,}" --dev "$DEV" --out "$OUT" \
      --encoder "$ENCODER" ${INIT:+--init "$INIT"} ${LR_ENC:+--lr-enc $LR_ENC} ${CKPT_EVERY:+--ckpt-every $CKPT_EVERY} ${LORA:+--lora $LORA} ${LORA_ALPHA:+--lora-alpha $LORA_ALPHA} ${INIT_LORA:+--init-lora $INIT_LORA} ${LORA_NORMS:+--lora-train-norms} ${TEACHER:+--teacher $TEACHER} ${KD:+--kd-weight $KD} ${KD_T:+--kd-temp $KD_T} \
      ${LR_HEAD:+--lr-head $LR_HEAD} ${SUBSET:+--subset $SUBSET} ${RESUME:+--resume $RESUME} >> "$OUT/multi.log" 2>&1
    rc=$?; echo "end $(date +%T) rc=$rc $OUT"; exit $rc
  ) &
  pids+=($!)
  sleep 20                                                    # stagger the model loads
done < "$SPEC"
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
nvidia-smi --query-gpu=memory.used --format=csv,noheader; date
[ $fail = 0 ] || { echo "!!!! a run FAILED (see OUT/multi.log)"; exit 1; }
