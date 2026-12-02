#!/bin/bash
# resources: 4 CPUs, 1 GPU, 16G RAM
# time limit: 00:10:00
# select_lr.py on finished sweep runs: RUNS or FITS ('+'-joined dirs), OUT (the best-run folder). Submit with depend=afterany on the runs.
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" || exit 1
RIME=${RIME:-$CLUSTER_ROOT}; cd "$RIME" || exit 1
export PYTHONPATH=$RIME
if [ -n "${FITS:-}" ]; then ${PY:-$TORCH_PY} -m tagger.experiments.final_v7.select_lr --fits ${FITS//+/ } --out "$OUT"
else ${PY:-$TORCH_PY} -m tagger.experiments.final_v7.select_lr --runs ${RUNS//+/ } --out "$OUT"; fi
