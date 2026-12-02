#!/bin/bash
# resources: 8 CPUs, 1 GPU, 64G RAM
# time limit: 00:45:00
# tagger/experiments/lora_extract/README.md. submit -v RIME=$W/rime_enc[,SAVE_INIT=64] tagger/experiments/lora_extract/job.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || exit 1
RIME=${RIME:-$CLUSTER_ROOT}; cd "$RIME" || exit 1
cache_env inductor triton xdg tmp hf mpl
source /etc/profile.d/modules.sh 2>/dev/null || true; module load cuda/13.0 2>/dev/null || true
source $CONDA_SH; conda activate $CONDA_MAIN_ENV; source $TRAINER_VENV/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$RIME
python -u -m tagger.experiments.lora_extract.extract --ckpt ${CKPT:-$W/final_v7/runs/C3/ckpt_8000.pt} --encoder $MURIL_DIR \
  --dev $W/final_v7/data_c2f/v5dev.jsonl --out ${OUT:-$W/final_v7/lora_extract} --save-init ${SAVE_INIT:-64} 2>&1 | grep -v Warning
