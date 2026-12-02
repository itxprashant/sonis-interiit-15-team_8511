#!/usr/bin/env bash
# Rsync the repo's code (no git, outputs, models, data dumps) to the cluster sandbox (${CLUSTER_RIME:-$W/rime}), then optionally submit from there.
#   shared/jobs/sync.sh                 # sync only
#   shared/jobs/sync.sh smoke           # sync + debug-queue smoke (LIMIT=2 per slice and pair)
#   shared/jobs/sync.sh full            # sync + full run on the standard queue
#   shared/jobs/sync.sh balance-smoke   # sync + the balance slice, LIMIT=8 per pair (BALANCE_PLAN.md)
#   shared/jobs/sync.sh balance-full    # sync + the whole balance slice
# Needs cluster.env at the repo root (cp cluster.env.example cluster.env; docs/cluster/cluster.md): CLUSTER_REMOTE (login) and W (sandbox).
# cluster.env is copied with the code: the jobs read it from the synced tree. CLUSTER_W / CLUSTER_RIME override W / the target folder.
# Outputs live in $W/eval_set_out (never inside $W/rime, which --delete rewrites). See docs/cluster/cluster.md for the rules.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # this repository's root from the script's own place (git's top level is the team repository's in its checkout)
cd "$ROOT"
unset W R                                       # a stray W in the laptop shell must not win over cluster.env
[ -f cluster.env ] || { echo "no cluster.env at the repo root: cp cluster.env.example cluster.env and fill it in (docs/cluster/cluster.md)" >&2; exit 1; }
source ./cluster.env
: "${CLUSTER_REMOTE:?set CLUSTER_REMOTE (user@login host) in cluster.env}"
REMOTE="$CLUSTER_REMOTE"
W="${CLUSTER_W:-$W}"
# The # scheduler directive -P / -o / -e lines of the job scripts are placeholders: the project and the log paths go on the submit line.
site() { echo "${JOB_PROJECT:+-P $JOB_PROJECT} -o $W/logs/$1.out -e $W/logs/$1.err"; }
[ -z "${1:-}" ] || [ -n "${JOB_PROJECT:-}" ] || echo "note: JOB_PROJECT is empty in cluster.env: submit keeps the placeholder # scheduler directive -P line" >&2
RIME_DIR="${CLUSTER_RIME:-$W/rime}"              # a fresh folder when flash stalls on the old one
ssh -o BatchMode=yes "$REMOTE" "mkdir -p $RIME_DIR $W/logs $W/eval_set_out"
# The cluster envs have no starlark package: the rule books go along as their caches (outputs/{rulebook,renderer_book}, keyed by
# a hash of the rule files), built here first so the synced copy always has the current ones.
PYTHONPATH=$PWD "${PYTHON:-python}" -c "from frontend.common.reading.rulebook.loader import build; from frontend.renderer.book import build as book; build(); book()" \
  || { echo "could not build the rule-book caches (needs the starlark-pyo3 package locally; PYTHON= a python that has it)" >&2; exit 1; }
rsync -a --delete --prune-empty-dirs \
  --include='/outputs/' --include='/outputs/rulebook/***' --include='/outputs/renderer_book/***' --exclude='/outputs/*' \
  --exclude='.git' --exclude='outputs' --exclude='models' --exclude='third_party' --exclude='docs' \
  --include='eval/runner/ref_voices/*.wav' --exclude='.venv*' --exclude='.env*' --exclude='.cache' --exclude='*.egg-info' --exclude='__pycache__' \
  --exclude='.pytest_cache' --exclude='.claude' --exclude='dataset_generation/data/tagging_pool' \
  --exclude='*.wav' --exclude='eval/out' \
  ./ "$REMOTE:$RIME_DIR/"
if git rev-parse --git-dir >/dev/null 2>&1; then sha="$(git rev-parse --short HEAD)$(git diff --quiet || echo '+dirty')"
else sha="no-git"; fi                          # a code.zip copy: the commit is the one named in freeze.txt
ssh -o BatchMode=yes "$REMOTE" "echo $sha > $RIME_DIR/.synced_sha"
echo "synced $sha -> $REMOTE:$RIME_DIR"
case "${1:-}" in
  smoke) ssh -o BatchMode=yes "$REMOTE" "cd ${CLUSTER_RIME:-$W/rime} && bash -lc 'submit $(site evalset) -q debug -l walltime=00:30:00 -v LIMIT=2 eval/jobs/build.sh'" ;;
  full)  ssh -o BatchMode=yes "$REMOTE" "cd ${CLUSTER_RIME:-$W/rime} && bash -lc 'submit $(site evalset) eval/jobs/build.sh'" ;;
  balance-smoke) ssh -o BatchMode=yes "$REMOTE" "cd ${CLUSTER_RIME:-$W/rime} && bash -lc 'submit $(site evalset) -q debug -l walltime=00:30:00 -v SET=balance,LIMIT=8,EVAL_SET_OUT=$W/eval_set_balance_smoke eval/jobs/build.sh'" ;;
  balance-full)  ssh -o BatchMode=yes "$REMOTE" "cd ${CLUSTER_RIME:-$W/rime} && bash -lc 'submit $(site evalset) -l walltime=02:30:00 -v SET=balance,EVAL_SET_OUT=$W/eval_set_balance eval/jobs/build.sh'" ;;
  "")    ;;
  *)     echo "unknown mode $1 (smoke | full | balance-smoke | balance-full)"; exit 2 ;;
esac
