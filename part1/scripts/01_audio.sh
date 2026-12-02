#!/bin/bash
# Stage 1 (CPU): prepared WAV + amplitude step + active speech for parquet shards J::NJ of PLANG (src.pre_asr.audio).
# ~10 s per 1,800-clip shard per process, so one 8-cpu job does a 140-shard pool in ~5 min.
#   PLANG=Maithili J=0 NJ=1 bash scripts/01_audio.sh          (8 CPUs, 48 GB RAM)
cd "$(dirname "$0")/.." && source scripts/env.sh || exit 1
need PLANG J NJ
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NCPUS=8
python -u -m src.pre_asr.audio --language "$PLANG" --k "$J" --n "$NJ"
rc=$?; echo "exit $rc $(date)"; exit $rc
