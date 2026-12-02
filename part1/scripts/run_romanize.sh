#!/bin/bash
# Romanization + packaging of one language on one machine: prepare -> (label pass 1 -> targets -> label pass 2, only
# when RELABEL=1: needs Gemma and the vLLM environment) -> final -> package. Without RELABEL the shipped lexicon
# weights/romanization/<language>_lexicon.tsv is applied, which needs no GPU. The manifest stage must be done. From
# the repository root:
#   bash scripts/run_romanize.sh Maithili              # apply the shipped lexicon
#   RELABEL=1 bash scripts/run_romanize.sh Maithili    # re-label with Gemma on every visible GPU (scripts/05_romanize.sh)
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: [RELABEL=1] bash scripts/run_romanize.sh <Language>" >&2; exit 2; }
cd "$(dirname "$0")/.."
source scripts/env.sh
known_language "$1"
L=$1; l=${L,,}; LOG=$P1_LOG_DIR/$l; mkdir -p "$LOG/romanize"
trap 'rc=$?; echo "FAILED (exit $rc): $L romanization; see the logs in $LOG/" >&2; exit $rc' ERR
echo "== $L: romanization  $(date)"
PLANG=$L STAGE=romanize_prepare bash scripts/merge.sh > "$LOG/romanize_prepare.log" 2>&1
if [ "${RELABEL:-0}" = 1 ]; then
  PLANG=$L PASS=1 J=0 NJ=1 bash scripts/05_romanize.sh > "$LOG/romanize_p1.log" 2>&1
  PLANG=$L STAGE=romanize_targets bash scripts/merge.sh > "$LOG/romanize_targets.log" 2>&1
  PLANG=$L PASS=2 J=0 NJ=1 bash scripts/05_romanize.sh > "$LOG/romanize_p2.log" 2>&1
fi
PLANG=$L STAGE="romanize_final package" bash scripts/merge.sh > "$LOG/romanize_final.log" 2>&1
echo "== $L: manifests written to manifests/$l/  $(date)"
