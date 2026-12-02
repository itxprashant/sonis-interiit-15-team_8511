#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 02:30:00
# Final tagger run: one variant (A: language in the CRF, B: language head) x one seed, 30k steps, checkpoint + dev every 2k, then plots.
# The log dir above must exist before submit.  Never submit without a debug smoke first (docs/cluster/cluster.md).
#   smoke:  submit -q debug -l walltime=00:20:00 -v VARIANT=A,SEED=4,SMOKE=1,OUT=$W/final_v7/runs/smoke_A tagger/experiments/final_v7/jobs/train.sh
#   full:   submit -v VARIANT=A,SEED=4,OUT=$W/final_v7/runs/A_s4 tagger/experiments/final_v7/jobs/train.sh
# Variables: INIT (warm-start ckpt), FREEZE_ENC=1 (heads only), LORA=<rank> (frozen encoder + LoRA adapters), SUBSET=<share> (bagging), LR_ENC, WARMUP, CKPT_EVERY; VARIANT (A|B, required), SEED (4), STEPS (30000), TRAIN (comma list FILE[:N], globs ok), DEV, OUT (run dir), ITEMS (optional items.json
# to decode at the end), SMOKE=1 (256 rows, 40 steps, checkpoint every 20), RIME (code dir, default $W/rime_v5r).
# Site values (W, MURIL_DIR, CONDA_SH, CONDA_MAIN_ENV, TRAINER_VENV) come from cluster.env; submit from the repo root (docs/cluster/cluster.md).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
: "${VARIANT:?set VARIANT=A or B}"
SEED=${SEED:-4}; STEPS=${STEPS:-30000}
TRAIN=${TRAIN:-$W/final_v7/data/train_*.jsonl}; TRAIN=${TRAIN//+/,}; DEV=${DEV:-$W/final_v7/data/v5dev.jsonl}   # "+" between files: submit -v splits on commas
OUT=${OUT:-$W/final_v7/runs/${VARIANT}_s${SEED}${SMOKE:+_smoke}}
RIME=${RIME:-$W/rime_v5r}; cd "$RIME" || exit 1
cache_env inductor triton xdg tmp hf mpl; mkdir -p "$OUT"
export ENCODER=${ENCODER:-$MURIL_DIR}
source /etc/profile.d/modules.sh 2>/dev/null || true
module load cuda/13.0 2>/dev/null || true
source $CONDA_SH
conda activate $CONDA_MAIN_ENV
source $TRAINER_VENV/bin/activate          # transformers 4.57.6 first on the path
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTHONPATH=$RIME
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; echo "sha $(cat .synced_sha 2>/dev/null) variant=$VARIANT seed=$SEED steps=$STEPS out=$OUT"
python -c "import matplotlib" 2>/dev/null || echo "!!!! matplotlib missing in this env: the plot step will fail (copy the run dir back and plot locally)"
echo "==== train $(date +%T)"
python -u -m tagger.experiments.final_v7.train --variant $VARIANT --seed $SEED --steps $STEPS --train "$TRAIN" --dev "$DEV" --out "$OUT" \
    ${INIT:+--init "$INIT"} ${FREEZE_ENC:+--freeze-enc} ${LR_ENC:+--lr-enc $LR_ENC} ${WARMUP:+--warmup $WARMUP} ${CKPT_EVERY:+--ckpt-every $CKPT_EVERY} ${LORA:+--lora $LORA} ${SUBSET:+--subset $SUBSET} \
    ${ITEMS:+--items "$ITEMS"} ${SMOKE:+--smoke} 2>&1 | grep -v Warning
rc=${PIPESTATUS[0]}
[ $rc -ne 0 ] && echo "!!!! train FAILED rc=$rc"
echo "==== plot $(date +%T)"
python -m tagger.experiments.final_v7.plot "$OUT" --out "$OUT/plots" || echo "!!!! plot FAILED"
ls "$OUT"; date
exit $rc
