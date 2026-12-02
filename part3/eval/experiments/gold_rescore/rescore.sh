#!/bin/bash
# resources: 8 CPUs, 32G RAM
# time limit: 00:30:00
# Rescore finished runs against the current eval gold (README here). CPU only. RUNS='+'-joined folder names under $W/holy_out.
# Writes $W/holy_out/$DST/<run>/ (DST default g2; a folder that exists is skipped: delete it or pick another DST).
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing"; exit 1; }
cd "$CLUSTER_ROOT" && export PYTHONPATH=$CLUSTER_ROOT PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8; cache_env xdg tmp
FAILED=(); DST=${DST:-g2}
for run in ${RUNS//+/ }; do
  [ -d "$W/holy_out/$DST/$run" ] && { echo "skip $run (exists)"; continue; }
  echo "==== rescore $run $(date +%T)"
  "$TORCH_PY" -m eval.experiments.gold_rescore.rescore "$W/holy_out/$run" "$W/holy_out/$DST/$run" || { echo "!!!! $run FAILED"; FAILED+=("$run"); }
done
echo "failed runs: ${FAILED[*]:-none}"; date
