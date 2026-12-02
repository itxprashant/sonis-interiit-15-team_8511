#!/usr/bin/env bash
# Released Part 2 inputs folder -> the items CSV of run_inference.sh / run_baseline.sh (CPU, seconds).
#
#   bash scripts/prepare_inputs.sh --inputs DIR --own-team TEAM --out items.csv [--report report.json]
#        [--team-id T] [--col ROLE=COLUMN ...]
#
# One item per (pooled speaker, reference sentence), own team excluded; key = team_id/item_id; out =
# <team_id>/<item_id>.wav under the --out-dir given to the generators. See python -m src.inference.prepare_inputs -h.
set -euo pipefail
source "$(dirname "$0")/_common.sh"
case "${1:-}" in ""|-h|--help) usage 0 ;; esac
need_python "$PY" "main" P2_PYTHON
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --inputs|--out|--report) ARGS+=("$1" "$(abspath "${2:?$1 needs a path}")"); shift 2 ;;
    --own-team|--team-id|--col) ARGS+=("$1" "${2:?$1 needs a value}"); shift 2 ;;
    *) die "unknown argument $1" ;;
  esac
done
exec "$PY" -m src.inference.prepare_inputs "${ARGS[@]}"
