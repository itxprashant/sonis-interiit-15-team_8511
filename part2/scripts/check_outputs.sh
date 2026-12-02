#!/usr/bin/env bash
# Completeness check of generated Part 2 outputs (CPU): every item of the items CSV has exactly one readable mono
# 16-bit WAV at 24 kHz, not silent, of a sane duration; exits 1 listing every problem.
#
#   bash scripts/check_outputs.sh --batch items.csv --out-dir DIR [--manifest manifest.csv] [--sr 24000]
#        [--min-sec 0.3] [--max-sec 120]
set -euo pipefail
source "$(dirname "$0")/_common.sh"
case "${1:-}" in ""|-h|--help) usage 0 ;; esac
need_python "$PY" "main" P2_PYTHON
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --batch|--out-dir|--manifest) ARGS+=("$1" "$(abspath "${2:?$1 needs a path}")"); shift 2 ;;
    --sr|--min-sec|--max-sec) ARGS+=("$1" "${2:?$1 needs a value}"); shift 2 ;;
    *) die "unknown argument $1" ;;
  esac
done
exec "$PY" -m src.inference.check_outputs "${ARGS[@]}"
