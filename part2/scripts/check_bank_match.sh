#!/usr/bin/env bash
# Bank check (tools/check_bank_match.py): rebuild the donor-bank candidate rows (and, with --select, the selection
# from the stored scores) from the training outputs and compare them row by row with the shipped bank.
#
#   bash scripts/check_bank_match.sh [--select] [--system S] [--bank bank.parquet] [--omni F] [--dev F] [--bho-omni F]
#                                    [--cand-emb F] [--common-scores F] [--bho-scores DIR]
#
# Defaults: the system's shipped bank (S = final: $P2_LARGE_DIR/bank/bank.parquet; voice_gain_baseline:
# $P2_LARGE_DIR/bank_voice_gain_baseline/bank.parquet) against its training outputs under $P2_WORK_DIR/training
# (see `python -m tools.check_bank_match -h`).
set -euo pipefail
source "$(dirname "$0")/_common.sh"

ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage 0 ;;
    --select) ARGS+=("$1"); shift ;;
    --system) ARGS+=("$1" "${2:?--system needs final or voice_gain_baseline}"); shift 2 ;;
    --bank|--omni|--dev|--bho-omni|--cand-emb|--common-scores|--bho-scores)
      ARGS+=("$1" "$(abspath "${2:?$1 needs a path}")"); shift 2 ;;
    *) echo "unknown argument $1" >&2; usage 2 ;;
  esac
done
need_python "$PY" "main" P2_PYTHON
exec "$PY" -m tools.check_bank_match "${ARGS[@]}"
