#!/bin/bash
# resources: 16 CPUs, 1 GPU, 160G RAM
# time limit: 02:00:00
# short_sense_pair: several job.sh runs at once on one GPU (phase 5b: a LoRA run uses a few GB of an 80 GB A100, and the
# queue takes only a few waiting jobs per user).
#   submit -v SPECS=<file> frontend/experiments/short_sense_pair/multi.sh
# SPECS: one run per line, job.sh's variables as K=V,K=V,... (as submit -v takes them); each run's output goes to
# $W/short_sense_pair/logs/<basename of its OUT>.out. THREADS (CPU threads a run, default 2). Fails if any run fails.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" || exit 1
: "${SPECS:?SPECS=<file of runs>}"
L=$W/short_sense_pair/logs; date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pids=(); names=()
while IFS= read -r line; do
  [ -z "$line" ] && continue
  out=$(tr ',' '\n' <<<"$line" | sed -n 's/^OUT=//p'); n=$(basename "${out:?OUT missing in: $line}")
  ( IFS=','; for kv in $line; do export "$kv"; done; export THREADS=${THREADS:-2}
    bash "$CLUSTER_ROOT/frontend/experiments/short_sense_pair/job.sh" ) > "$L/$n.out" 2>&1 &
  pids+=($!); names+=("$n"); echo "started $n pid $!"
  sleep 20                                         # stagger model loading
done < "$SPECS"
rc=0
for i in "${!pids[@]}"; do
  wait "${pids[$i]}"; r=$?; echo "$(date +%T) ${names[$i]} rc=$r"; [ $r -ne 0 ] && rc=1
done
nvidia-smi --query-gpu=memory.used --format=csv,noheader; date
exit $rc
