#!/usr/bin/env bash
# The declared Part 2 baseline (zero-shot base OmniVoice cloning the original enrollment) on an items CSV, slice J
# of N (run the slices in parallel, one per GPU). Same CSV and output naming as run_inference.sh.
#
#   bash scripts/run_baseline.sh --batch items.csv --out-dir DIR [--part J --parts N] [--seed N]
#
# Needs the main environment (P2_PYTHON) and the public checkpoints omnivoice, whisper-large-v3 and
# indic-transcribe-flex (P2_MODELS_DIR; scripts/download.sh).
set -euo pipefail
source "$(dirname "$0")/_common.sh"
case "${1:-}" in ""|-h|--help) usage 0 ;; esac
need_python "$PY" "main" P2_PYTHON
ARGS=(); BATCH=""
while [ $# -gt 0 ]; do
  case "$1" in
    --batch) BATCH=$(abspath "${2:?--batch needs a CSV}"); ARGS+=(--batch "$BATCH"); shift 2 ;;
    --out-dir) ARGS+=(--out-dir "$(abspath "${2:?--out-dir needs a folder}")"); shift 2 ;;
    --part|--parts|--seed) ARGS+=("$1" "${2:?$1 needs a value}"); shift 2 ;;
    *) die "unknown argument $1" ;;
  esac
done
[ -f "$BATCH" ] || die "batch CSV not found: ${BATCH:-<none>} (--batch)"
for m in omnivoice whisper-large-v3 indic-transcribe-flex; do
  [ -d "$(config_path "C.MODEL['$m']")" ] || \
    die "public model '$m' missing under $(config_path C.MODELS_DIR) (set P2_MODELS_DIR; bash scripts/download.sh)"
done
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
exec "$PY" -u -m src.inference.baseline_cli "${ARGS[@]}"
