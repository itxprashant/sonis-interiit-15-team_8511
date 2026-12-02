#!/bin/bash
# resources: 4 CPUs, 1 GPU, 32G RAM
# time limit: 00:20:00
# C3 filter (c3_filter.py): data_c3 + data_c3b gen / salvage -> data_c3g.   submit -q high -v RIME=$W/rime_fix dataset_generation/data/final_v7/jobs/c3_filter.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" || exit 1
RIME=${RIME:-$W/rime_fix}; cd "$RIME" || exit 1
export PYTHONPATH=$RIME PYTHONUNBUFFERED=1
F=$W/final_v7
${PY:-$TORCH_PY} -m dataset_generation.data.final_v7.c3_filter ${OUT:-$F/data_c3g} $F/data_c3/gen/train_v7.jsonl $F/data_c3/salvage/salvage.jsonl \
  $F/data_c3b/gen/train_v7.jsonl $F/data_c3b/salvage/salvage.jsonl || { echo "!!!! c3_filter FAILED"; exit 1; }
date
