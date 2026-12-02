#!/bin/bash
# resources: 8 CPUs, 1 GPU, 48G RAM
# time limit: 00:30:00
# Clock / date swaps over data_c2d/train_v7.jsonl -> data_c2d/swaps2/ (clock_date_swaps.py).
#   submit -q high -v RIME=$W/rime_fix dataset_generation/data/final_v7/jobs/cdswaps.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" || exit 1
RIME=${RIME:-$W/rime_fix}; cd "$RIME" || exit 1
export PYTHONPATH=$RIME PYTHONUNBUFFERED=1
D=${D:-$W/final_v7/data_c2d}                                              # C2f: D=$W/final_v7/data_c2f
${PY:-$TORCH_PY} -m dataset_generation.data.final_v7.clock_date_swaps $D/train_v7.jsonl $D/swaps2 \
  || { echo "!!!! swaps FAILED"; exit 1; }
wc -l $D/swaps2/*.jsonl; date
