#!/usr/bin/env bash
# depth_arms on the cluster (README.md). Code must be synced first:
#   CLUSTER_RIME=$W/rime_endterm shared/jobs/sync.sh
#   tagger/experiments/depth_arms/submit.sh smoke   # debug (SMOKE_Q=standard if debug is full): 40-step train on the 1/8 arm
#   AFTER=<jobid> ... train|read                    # chain on the smoke / the train jobs
#   tagger/experiments/depth_arms/submit.sh train   # standard: the three 30k-step runs -> $W/final_v7/runs/depth_{8,4,2}
#   tagger/experiments/depth_arms/submit.sh read    # standard: pick.sh on dev-R tune+hold, validation, test -> $W/depth_arms/{devr,val,test}
# Needs cluster.env at the repo root (docs/cluster/cluster.md): CLUSTER_REMOTE (login) and W (sandbox).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"   # this repository's root from the script's own place (git's top level is the team repository's in its checkout)
unset W R                                                       # a stray W in the laptop shell must not win over cluster.env
[ -f "$ROOT/cluster.env" ] || { echo "no cluster.env at the repo root: cp cluster.env.example cluster.env and fill it in (docs/cluster/cluster.md)" >&2; exit 1; }
source "$ROOT/cluster.env"
: "${CLUSTER_REMOTE:?set CLUSTER_REMOTE (user@login host) in cluster.env}"
W="${CLUSTER_W:-$W}"
RIME="${CLUSTER_RIME:-$W/rime_endterm}"
DATA=$W/final_v7/data/train_v7.jsonl
declare -A N=([8]=15993 [4]=31986 [2]=63973)
DEP=${AFTER:+-W depend=afterok:$AFTER}   # AFTER=<jobid>[:<jobid>...] chains on finished jobs
q() { ssh -o BatchMode=yes "$CLUSTER_REMOTE" "cd $RIME && bash -lc '$1'"; }
case "${1:-}" in
  smoke) q "submit -q ${SMOKE_Q:-debug} -l walltime=00:20:00 -v VARIANT=B,SEED=4,SMOKE=1,TRAIN=$DATA:${N[8]},OUT=$W/depth_arms/smoke,RIME=$RIME tagger/experiments/final_v7/jobs/train.sh" ;;
  train) for k in ${ARMS:-8 4 2}; do           # ARMS="8" resubmits one arm
           q "submit -N dv7_d$k $DEP -v VARIANT=B,SEED=4,TRAIN=$DATA:${N[$k]},OUT=$W/final_v7/runs/depth_$k,RIME=$RIME tagger/experiments/final_v7/jobs/train.sh"
         done ;;
  read)  R=depth_8+depth_4+depth_2
         q "mkdir -p $W/depth_arms && submit -N dv7_rd $DEP -v RUNS=$R,OUT=$W/depth_arms/devr,RIME=$RIME tagger/experiments/final_v7/jobs/pick.sh"
         q "submit -N dv7_rv $DEP -v RUNS=$R,SET=clean,SPLITS=validation,OUT=$W/depth_arms/val,RIME=$RIME tagger/experiments/final_v7/jobs/pick.sh"
         q "submit -N dv7_rt $DEP -v RUNS=$R,SET=clean,SPLITS=test,OUT=$W/depth_arms/test,RIME=$RIME tagger/experiments/final_v7/jobs/pick.sh" ;;
  *) echo "usage: $0 smoke|train|read"; exit 2 ;;
esac
