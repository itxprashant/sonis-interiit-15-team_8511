#!/usr/bin/env bash
# Donor-match check (tools/check_donor_match.py): recompute the donor picks of a reference run with this
# repository's code and bank and compare them item by item (exit 0 = every pick matches).
#
#   bash scripts/check_donor_match.sh --shards-dir S --results-dir R [--prefixes P1,P2] [--arm A] [--enroll-dir D]
#                                     [--reprocess] [--ref-bank DIR] [--system final|voice_gain_baseline]
#                                     [--out donor_match.csv] [--seed N]
#
# See `python -m tools.check_donor_match -h` for the reference format. Needs the system's donor bank (P2_LARGE_DIR)
# and the ECAPA model (P2_MODELS_DIR); --reprocess also needs P2_DENOISE_PYTHON.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

[ $# -eq 0 ] && usage 2
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage 0 ;;
    --shards-dir|--results-dir|--enroll-dir|--ref-bank|--out) ARGS+=("$1" "$(abspath "${2:?$1 needs a path}")"); shift 2 ;;
    --prefixes|--arm|--system|--seed) ARGS+=("$1" "${2:?$1 needs a value}"); shift 2 ;;
    --reprocess) ARGS+=("$1"); shift ;;
    *) echo "unknown argument $1" >&2; usage 2 ;;
  esac
done
need_python "$PY" "main" P2_PYTHON
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$PY" -m tools.check_donor_match "${ARGS[@]}"
