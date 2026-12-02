#!/bin/bash
# resources: 4 CPUs
# time limit: 00:30:00
# Merge Gemma tag shards -> dataset_generation/data/gemma_labels/out/train/gemma_v1.jsonl.gz + stats.md. CPU only, free debug queue.
#   submit -v RIME=$PWD,PY=/path/to/python dataset_generation/data/gemma_labels/jobs/build_train.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
set -eo pipefail
cd "${RIME:?set RIME to the repo root}"
date; ${PY:?set PY to a python} -u dataset_generation/data/gemma_labels/build_train.py ${BUILD_ARGS:-}; date
