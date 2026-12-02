#!/usr/bin/env bash
# Rsync the repo's code to this run's own cluster folder $W/prosody_goal/code (the shared $W/rime holds files of another
# login that rsync cannot replace). Same excludes as shared/jobs/sync.sh. Prints the synced sha.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # this repository's root from the script's own place (git's top level is the team repository's in its checkout)
REMOTE="${CLUSTER_REMOTE:-user@login.example.org}"
W="${CLUSTER_W:-/path/to/workdir/member_a}"
CODE="$W/prosody_goal/code"
ssh -o BatchMode=yes "$REMOTE" "mkdir -p $CODE $W/logs"
rsync -a --delete --prune-empty-dirs \
  --exclude='.git' --exclude='outputs' --exclude='models' --exclude='third_party' --exclude='docs' --exclude='.worktrees' \
  --exclude='.venv*' --exclude='.env*' --exclude='.cache' --exclude='*.egg-info' --exclude='__pycache__' \
  --exclude='.pytest_cache' --exclude='dataset_generation/data/tagging_pool' --exclude='eval/data/handwritten/submission.zip' \
  --exclude='tagger/experiments/tagger_bakeoff/exp.*' --exclude='*.wav' --exclude='eval/out' \
  ./ "$REMOTE:$CODE/"
sha="$(git rev-parse --short HEAD)$(git diff --quiet -- . ':!docs/cluster/cluster.md' ':!docs/cluster/cluster_reference.md' ':!shared/jobs/sync.sh' ':!eval/jobs/run.sh' ':!frontend/experiments/frontend_train_e2e/cluster_sync.sh' || echo '+dirty')"
ssh -o BatchMode=yes "$REMOTE" "echo $sha > $CODE/.synced_sha"
echo "synced $sha -> $REMOTE:$CODE"
