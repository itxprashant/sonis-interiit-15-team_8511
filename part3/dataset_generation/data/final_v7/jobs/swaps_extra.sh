#!/bin/bash
# resources: 8 CPUs, 1 GPU, 48G RAM
# time limit: 00:40:00
# swaps.py with chosen families over one training file:  IN (jsonl), OUT (dir), FAMILIES ('+'-joined, e.g. unit_symbol)
#   submit -q high -v RIME=$W/rime_fix,IN=$W/final_v7/data_c2g/train_v7.jsonl,OUT=$W/final_v7/data_c2g/swaps3,FAMILIES=unit_symbol dataset_generation/data/final_v7/jobs/swaps_extra.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" || exit 1
: "${IN:?IN=<train jsonl>}" "${OUT:?OUT=<dir>}" "${FAMILIES:?FAMILIES=a+b}"
RIME=${RIME:-$W/rime_fix}; cd "$RIME" || exit 1
export PYTHONPATH=$RIME PYTHONUNBUFFERED=1
${PY:-$TORCH_PY} -m dataset_generation.data.final_v7.swaps "$IN" "$OUT" --families "${FAMILIES//+/,}" || { echo "!!!! swaps FAILED"; exit 1; }
wc -l "$OUT"/*.jsonl; cat "$OUT/stats.md" | head -12; date
