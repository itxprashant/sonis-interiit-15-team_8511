#!/bin/bash
# resources: 4 CPUs, 32G RAM
# time limit: 00:30:00
# Build the sprint training files on the cluster from the Gemma v5a labels in $D (build_data.py; outputs into $D, report $D/build_report.md).
# Train jobs chain on it: submit -W depend=afterok:<this job> ... jobs/train.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
set -eo pipefail
W=${W:-/path/to/workdir/member_a}; D=$W/tagger_v5/data
A=/path/to/workdir/member_b; PY=${PY:-$A/envs/eval/bin/python}
cd "$W/rime"; export PYTHONPATH=$W/rime PYTHONUNBUFFERED=1
date; echo "synced $(cat .synced_sha 2>/dev/null)"
$PY -u -m tagger.experiments.two_level.build_data --labels $D --v1 $D/gemma_v1.jsonl.gz --out $D
wc -l $D/v5_*.jsonl $D/*rule16.jsonl
date
