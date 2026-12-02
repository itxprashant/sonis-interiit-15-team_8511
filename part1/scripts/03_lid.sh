#!/bin/bash
# Stage 3 (1 A100): Vaani-LID_v0 on clips J::NJ of audio.csv (src.post_asr.lid). ~32k clips per A100-hour; 10 slices of a 260k-clip pool take ~50 min each (resumable).
#   PLANG=Maithili J=0 NJ=4 CUDA_VISIBLE_DEVICES=0 bash scripts/03_lid.sh      (1 GPU, 4 CPUs, 48 GB RAM per slice)
cd "$(dirname "$0")/.." && source scripts/env.sh || exit 1
need PLANG J NJ
python -u -m src.post_asr.lid --language "$PLANG" --k "$J" --n "$NJ"
rc=$?; echo "exit $rc $(date)"; exit $rc
