#!/usr/bin/env bash
# Sync the repo to the cluster (${CLUSTER_RIME:-$W/rime}, via shared/jobs/sync.sh) and submit the holy bench from there.
#   eval/jobs/run.sh smoke      # debug queue, 1 reply per pair x slice, STRICT
#   eval/jobs/run.sh full       # standard queue, the whole test split (TAG=v1 unless set)
#   VARS="STAGES=tts+asr:core+score" eval/jobs/run.sh full     # rerun some stages
#   eval/jobs/run.sh judge-smoke | judge   # the LLM judge on a finished run (SRC=v7_rules unless set; jobs/judge.sh)
# Needs cluster.env at the repo root (cp cluster.env.example cluster.env; docs/cluster/cluster.md): CLUSTER_REMOTE (login) and W (sandbox).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # this repository's root from the script's own place (git's top level is the team repository's in its checkout)
cd "$ROOT"
unset W R                                                       # a stray W in the laptop shell must not win over cluster.env
[ -f cluster.env ] || { echo "no cluster.env at the repo root: cp cluster.env.example cluster.env and fill it in (docs/cluster/cluster.md)" >&2; exit 1; }
source ./cluster.env
: "${CLUSTER_REMOTE:?set CLUSTER_REMOTE (user@login host) in cluster.env}"
W="${CLUSTER_W:-$W}"
REMOTE="$CLUSTER_REMOTE"
# The # scheduler directive -P / -o / -e lines of the job scripts are placeholders: the project and the log paths go on the submit line.
site() { echo "${JOB_PROJECT:+-P $JOB_PROJECT} -o $W/logs/$1.out -e $W/logs/$1.err"; }
[ -n "${JOB_PROJECT:-}" ] || echo "note: JOB_PROJECT is empty in cluster.env: submit keeps the placeholder # scheduler directive -P line" >&2
shared/jobs/sync.sh
P=eval/jobs/holy.sh
case "${1:-}" in
  smoke) ssh -o BatchMode=yes "$REMOTE" "cd ${CLUSTER_RIME:-$W/rime} && bash -lc 'submit $(site holy) -q debug -l walltime=00:30:00 -v SMOKE=1,TAG=${TAG:-v1}${VARS:+,$VARS} $P'" ;;
  full)  ssh -o BatchMode=yes "$REMOTE" "cd ${CLUSTER_RIME:-$W/rime} && bash -lc 'submit $(site holy) -v TAG=${TAG:-v1}${VARS:+,$VARS} $P'" ;;
  judge-smoke) ssh -o BatchMode=yes "$REMOTE" "cd ${CLUSTER_RIME:-$W/rime} && bash -lc 'submit $(site judge) -q debug -l walltime=00:30:00 -v SMOKE=1,SRC=${SRC:-v7_rules}${VARS:+,$VARS} eval/jobs/judge.sh'" ;;
  judge) ssh -o BatchMode=yes "$REMOTE" "cd ${CLUSTER_RIME:-$W/rime} && bash -lc 'submit $(site judge) -v SRC=${SRC:-v7_rules}${VARS:+,$VARS} eval/jobs/judge.sh'" ;;
  *)     echo "usage: $0 smoke|full|judge-smoke|judge"; exit 2 ;;
esac
