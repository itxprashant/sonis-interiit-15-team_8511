#!/usr/bin/env bash
# Upload the merged E1 bench (bench.jsonl + only the wavs the E4 judges read) to $W/prosody_goal/bench/ on the cluster.
#   eval/experiments/prosody_goal/e4_upload_bench.sh LOCAL_BENCH_DIR [--all]
# Local wav/ holds symlinks, hence rsync -L. The wav list is e4_judges.wavlist (the union of every judge's subset); --all sends every wav.
set -euo pipefail
SRC=${1:?usage: e4_upload_bench.sh LOCAL_BENCH_DIR [--all]}
cd "$(dirname "$0")/../../.."   # this repository's root from the script's own place (git's top level is the team repository's in its checkout)
REMOTE="${CLUSTER_REMOTE:-user@login.example.org}"
W="${CLUSTER_W:-/path/to/workdir/member_a}"
DEST="$W/prosody_goal/bench"
ssh -o BatchMode=yes "$REMOTE" "mkdir -p $DEST/wav $W/logs"
rsync -aL --partial "$SRC/bench.jsonl" "$REMOTE:$DEST/bench.jsonl"
[ -f "$SRC/skipped.jsonl" ] && rsync -aL "$SRC/skipped.jsonl" "$REMOTE:$DEST/skipped.jsonl"
if [ "${2:-}" = "--all" ]; then
  rsync -aL --partial --info=progress2 "$SRC/wav/" "$REMOTE:$DEST/wav/"
else
  LIST=$(mktemp)
  trap 'rm -f "$LIST"' EXIT
  "${PYTHON:-.venv/bin/python}" -m eval.experiments.prosody_goal.e4_judges wavlist "$SRC" "$LIST"
  rsync -aL --partial --info=progress2 --files-from="$LIST" "$SRC/" "$REMOTE:$DEST/"
fi
echo "uploaded $SRC -> $REMOTE:$DEST"
