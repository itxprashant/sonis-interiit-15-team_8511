#!/usr/bin/env bash
# Part 2 inference: enrollment clip (<= 30 s, hi / ta / en) + target text -> one 24 kHz WAV in the enrollee's voice.
#
# One item:
#   bash scripts/run_inference.sh --enroll E.wav --enroll-lang hi|ta|en \
#        --text "..." --lang hi|ta|en|bho --out out.wav [--key K] [--system final|voice_gain_baseline] [--seed N]
# A batch (CSV columns enrollment, enroll_lang, text, lang, key [, out]; a relative out is relative to --out-dir):
#   bash scripts/run_inference.sh --batch items.csv --out-dir DIR [--part J --parts N] [--system ...] [--seed N]
#
# --key sets the generation seed (default: the output file name); --part J --parts N runs slice J of N of the batch
# (run the slices in parallel, one per GPU). The target text is synthesised exactly as given (no normalisation).
# No enrollment transcript is an input: the system transcribes the enrollment itself (indic-transcribe-flex for
# hi / ta, whisper-large-v3 for en).
# Needs: the three environments (P2_PYTHON, P2_DENOISE_PYTHON, P2_SEEDVC_PYTHON; scripts/setup_envs.sh), the public
# checkpoints (P2_MODELS_DIR; scripts/download.sh), the Seed-VC code (P2_SEEDVC_CODE), and the large-files folder
# (P2_LARGE_DIR: weights/ and bank/). Intermediate files go to $P2_WORK_DIR/inference/ (default <repo>/work).
set -euo pipefail
source "$(dirname "$0")/_common.sh"

ARGS=(); MODE=""; SYSTEM=final; ENROLL=""; LANG_T=""; ELANG=""; BATCH=""
[ $# -eq 0 ] && usage 2
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage 0 ;;
    --enroll) ENROLL=$(abspath "${2:?--enroll needs a file}"); ARGS+=(--enroll "$ENROLL"); MODE=one; shift 2 ;;
    --out) ARGS+=(--out "$(abspath "${2:?--out needs a file}")"); shift 2 ;;
    --batch) BATCH=$(abspath "${2:?--batch needs a CSV}"); ARGS+=(--batch "$BATCH"); MODE=batch; shift 2 ;;
    --out-dir) ARGS+=(--out-dir "$(abspath "${2:?--out-dir needs a folder}")"); shift 2 ;;
    --lang) LANG_T=${2:?}; ARGS+=(--lang "$2"); shift 2 ;;
    --enroll-lang) ELANG=${2:?}; ARGS+=(--enroll-lang "$2"); shift 2 ;;
    --system) SYSTEM=${2:?}; ARGS+=(--system "$2"); shift 2 ;;
    --text|--key|--part|--parts|--seed) ARGS+=("$1" "${2?$1 needs a value}"); shift 2 ;;
    *) echo "unknown argument $1" >&2; usage 2 ;;
  esac
done

# ---- inputs
case "$MODE" in
  one)
    [ -f "$ENROLL" ] || die "enrollment not found: $ENROLL"
    case "$ELANG" in hi|ta|en) ;; *) die "--enroll-lang must be hi, ta or en (got '${ELANG}')" ;; esac
    case "$LANG_T" in hi|ta|en|bho) ;; *) die "--lang must be hi, ta, en or bho (got '${LANG_T}')" ;; esac ;;
  batch) [ -f "$BATCH" ] || die "batch CSV not found: $BATCH" ;;
  *) die "give either --enroll ... (one item) or --batch items.csv (see -h)" ;;
esac
case "$SYSTEM" in final|voice_gain_baseline) ;; *) die "--system must be final or voice_gain_baseline" ;; esac

# ---- environments, code, models, weights
need_python "$PY" "main" P2_PYTHON
need_python "${P2_DENOISE_PYTHON:-python3.10}" "DeepFilterNet" P2_DENOISE_PYTHON
need_python "${P2_SEEDVC_PYTHON:-python}" "Seed-VC" P2_SEEDVC_PYTHON
[ -f "$(config_path C.SEEDVC_CODE)/inference.py" ] || \
  die "Seed-VC code not found at $(config_path C.SEEDVC_CODE) (set P2_SEEDVC_CODE; bash scripts/download.sh)"
for m in omnivoice whisper-large-v3 indic-transcribe-flex spkrec-ecapa-voxceleb seed-vc campplus \
         bigvgan-v2-22khz-80band-256x whisper-small; do
  [ -d "$(config_path "C.MODEL['$m']")" ] || \
    die "public model '$m' missing under $(config_path C.MODELS_DIR) (set P2_MODELS_DIR; bash scripts/download.sh)"
done
OMNI=$(config_path "C.SYSTEMS['$SYSTEM']['omnivoice']"); SVC=$(config_path "C.SYSTEMS['$SYSTEM']['seedvc']")
BANK=$(config_path "C.SYSTEMS['$SYSTEM']['bank']")
[ -d "$OMNI/adapter" ] || die "OmniVoice adapter of '$SYSTEM' missing: $OMNI/adapter (set P2_LARGE_DIR)"
[ -f "$OMNI/prompts/prompts.pt" ] || die "language prompts of '$SYSTEM' missing: $OMNI/prompts/prompts.pt (set P2_LARGE_DIR)"
[ -f "$SVC" ] || die "Seed-VC checkpoint of '$SYSTEM' missing: $SVC (set P2_LARGE_DIR)"
for f in bank.parquet emb_ecapa.npy means.json clips; do
  [ -e "$BANK/$f" ] || \
    die "donor bank of '$SYSTEM' incomplete: $BANK/$f missing (set P2_LARGE_DIR, or P2_BANK_DIR / P2_VG_BANK_DIR)"
done

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
exec "$PY" -u -m src.inference.cli "${ARGS[@]}"
