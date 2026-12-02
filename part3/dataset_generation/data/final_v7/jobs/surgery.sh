#!/bin/bash
# resources: 8 CPUs, 1 GPU, 48G RAM
# time limit: 00:30:00
# Label surgery data_c2 -> data_c2d (surgery.py). submit -q high -v RIME=$W/rime_fix dataset_generation/data/final_v7/jobs/surgery.sh
#   OUT=<dir> writes elsewhere (C2f, 1 Dec: rule D + the undotted table keys -> OUT=$W/final_v7/data_c2f; data_c2d stays as C2d / C2e used it)
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" || exit 1
RIME=${RIME:-$W/rime_fix}; cd "$RIME" || exit 1
export PYTHONPATH=$RIME PYTHONUNBUFFERED=1
${PY:-$TORCH_PY} -m dataset_generation.data.final_v7.surgery --src $W/final_v7/data_c2 --out ${OUT:-$W/final_v7/data_c2d} --base $W/final_v7/data/train_v7.jsonl \
  || { echo "!!!! surgery FAILED"; exit 1; }
find ${OUT:-$W/final_v7/data_c2d} -name "*.jsonl" | xargs wc -l | tail -15; date
