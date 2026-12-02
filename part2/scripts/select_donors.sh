#!/usr/bin/env bash
# Inference step 2 on its own: the bank donor picked for each enrollment (src.inference.select_donors).
#
#   bash scripts/select_donors.sh --in enrollments.csv --out picks.csv [--preprocess] [--system final|voice_gain_baseline]
#                                 [--seed N]
#
# enrollments.csv columns: enrollment (wav), enroll_lang (hi / ta / en), lang (target: hi / ta / en / bho).
# Without --preprocess the given audio is taken as the processed enrollment (already denoised + loudness-processed);
# with --preprocess steps 0-1 run first (needs P2_DENOISE_PYTHON). Needs the system's donor bank under P2_LARGE_DIR
# (bank/ for final, bank_voice_gain_baseline/ for the voice-gain baseline).
set -euo pipefail
source "$(dirname "$0")/_common.sh"

ARGS=(); IN=""; OUT=""; SYSTEM=final
[ $# -eq 0 ] && usage 2
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage 0 ;;
    --in) IN=$(abspath "${2:?--in needs a CSV}"); ARGS+=(--in "$IN"); shift 2 ;;
    --out) OUT=$(abspath "${2:?--out needs a CSV}"); ARGS+=(--out "$OUT"); shift 2 ;;
    --preprocess) ARGS+=(--preprocess); need_python "${P2_DENOISE_PYTHON:-python3.10}" DeepFilterNet P2_DENOISE_PYTHON
                  shift ;;
    --system) SYSTEM=${2:?--system needs final or voice_gain_baseline}; ARGS+=("$1" "$2"); shift 2 ;;
    --seed) ARGS+=("$1" "${2:?$1 needs a value}"); shift 2 ;;
    *) echo "unknown argument $1" >&2; usage 2 ;;
  esac
done
[ -n "$IN" ] && [ -n "$OUT" ] || usage 2
[ -f "$IN" ] || die "enrollments CSV not found: $IN"
need_python "$PY" "main" P2_PYTHON
case "$SYSTEM" in final|voice_gain_baseline) ;; *) die "--system must be final or voice_gain_baseline" ;; esac
BANK=$(config_path "C.SYSTEMS['$SYSTEM']['bank']")
[ -f "$BANK/bank.parquet" ] && [ -f "$BANK/emb_ecapa.npy" ] && [ -f "$BANK/means.json" ] || \
  die "donor bank of '$SYSTEM' not found in $BANK (set P2_LARGE_DIR, or P2_BANK_DIR / P2_VG_BANK_DIR)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$PY" -m src.inference.select_donors "${ARGS[@]}"
