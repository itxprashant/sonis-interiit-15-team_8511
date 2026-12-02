#!/bin/bash
# resources: 8 CPUs, 1 GPU, 64G RAM
# time limit: 01:00:00
# frontend/experiments/xlit_mlm_large/README.md. submit -v RIME=$W/rime_enc,LARGE=<muril-large with MLM head> frontend/experiments/xlit_mlm_large/job.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || exit 1
RIME=${RIME:-$CLUSTER_ROOT}; cd "$RIME" || exit 1
cache_env inductor triton xdg tmp hf mpl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$RIME
source /etc/profile.d/modules.sh 2>/dev/null || true; module load cuda/13.0 2>/dev/null || true
$TORCH_PY -u -m frontend.experiments.xlit_mlm_large.eval --dakshina /path/to/workdir/data/dakshina/dakshina_dataset_v1.0 \
  --xlit $XLIT_MODEL_DIR --mlm base=$MURIL_DIR --mlm large=${LARGE:?LARGE=path} --n ${N:-400} --lams 0.1,0.2,0.3 \
  --out $W/final_v7/xlit_mlm_large.json 2>&1 | grep -v Warning
