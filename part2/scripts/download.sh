#!/usr/bin/env bash
# Download the public checkpoints (pinned revisions, include/config.py HF) and the public Seed-VC / UTMOSv2 code
# (pinned commits) with tools/download_models.py.
#
#   bash scripts/download.sh [MODELS_DIR] [--inference-only] [--no-deepfilternet]
#
#   MODELS_DIR          where the checkpoints go (default: $P2_MODELS_DIR, else <repo>/models); export the same
#                       folder as P2_MODELS_DIR afterwards
#   --inference-only    only what inference needs (no evaluation / training models, no UTMOSv2 code)
#   --no-deepfilternet  skip fetching the DeepFilterNet 3 weights (they are otherwise fetched with $P2_DENOISE_PYTHON)
#
# Code goes to $P2_SEEDVC_CODE (default <repo>/third_party/seed-vc) and $P2_UTMOS_CODE (<repo>/third_party/UTMOSv2).
# The indic-transcribe models (flex: inference, evaluation, training; core: evaluation) are gated: accept their licence on Hugging Face and run
# `hf auth login` first. The trained weights and the donor banks are NOT downloaded here: they are the large-files
# folder (P2_LARGE_DIR) shipped with the submission.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

INFER_ONLY=0; DFN=1
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage 0 ;;
    --inference-only) INFER_ONLY=1; shift ;;
    --no-deepfilternet) DFN=0; shift ;;
    -*) echo "unknown option $1" >&2; usage 2 ;;
    *) export P2_MODELS_DIR; P2_MODELS_DIR=$(abspath "$1"); shift ;;
  esac
done
need_python "$PY" "main" P2_PYTHON
echo "models -> $(config_path C.MODELS_DIR)"
if [ "$INFER_ONLY" = 1 ]; then
  "$PY" tools/download_models.py models omnivoice whisper-large-v3 indic-transcribe-flex spkrec-ecapa-voxceleb seed-vc \
    campplus bigvgan-v2-22khz-80band-256x whisper-small
else
  "$PY" tools/download_models.py models
  "$PY" tools/download_models.py utmos-code
fi
"$PY" tools/download_models.py seedvc-code
if [ "$DFN" = 1 ]; then
  DPY=${P2_DENOISE_PYTHON:-python3.10}
  need_python "$DPY" "DeepFilterNet" P2_DENOISE_PYTHON
  PATH="$REPO/src/inference/nogit:$PATH" "$DPY" tools/download_models.py deepfilternet
fi
echo "done. export P2_MODELS_DIR=$(config_path C.MODELS_DIR)"
