#!/usr/bin/env bash
# Rsync the repo's code (not data dumps, outputs, models, docs, git) to the cluster sandbox. See docs/cluster/cluster.md.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # this repository's root from the script's own place (git's top level is the team repository's in its checkout)
REMOTE="${CLUSTER_REMOTE:-user@login.example.org}"
W="${CLUSTER_W:-/path/to/workdir/member_a}"
ssh -o BatchMode=yes "$REMOTE" "mkdir -p $W/rime $W/logs $W/models"
rsync -a --delete --prune-empty-dirs \
  --exclude='.git' --exclude='outputs' --exclude='models' --exclude='third_party' --exclude='docs' \
  --exclude='.venv*' --exclude='.env*' --exclude='.cache' --exclude='*.egg-info' --exclude='__pycache__' \
  --exclude='.pytest_cache' --exclude='dataset_generation/data/tagging_pool' --exclude='frontend_pipeline/data/scorer_val/raw' \
  --exclude='tagger/experiments/tagger_bakeoff/exp.*' --exclude='frontend_pipeline/eval/audio_bench' --exclude='*.wav' \
  ./ "$REMOTE:$W/rime/"
git rev-parse --short HEAD > /tmp/rime_sha_$$ && scp -q /tmp/rime_sha_$$ "$REMOTE:$W/rime/.synced_sha"; rm -f /tmp/rime_sha_$$
echo "synced $(git rev-parse --short HEAD)$(git diff --quiet || echo '+dirty') -> $REMOTE:$W/rime"
