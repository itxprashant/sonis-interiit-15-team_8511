#!/bin/bash
# resources: 4 CPUs
# time limit: 00:30:00
# Build dataset_generation/data/gemma_labels/out/clean/rows.jsonl from the green datasets. CPU only, free debug queue.
# Submit from the repo root (see ../README.md for -o/-e):
#   submit -v RIME=$PWD,PY=/path/to/python,DATASETS_GREEN=...,P3_INPUTS=... dataset_generation/data/gemma_labels/jobs/clean.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
set -eo pipefail
cd "${RIME:?set RIME to the repo root}"
export DATASETS_GREEN P3_INPUTS
date; ${PY:?set PY to a python with pyarrow} --version
$PY -u dataset_generation/data/gemma_labels/clean.py ${CLEAN_ARGS:-}
date
