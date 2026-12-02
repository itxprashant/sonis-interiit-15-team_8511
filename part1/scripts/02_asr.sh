#!/bin/bash
# Stage 2: ASR for job J of NJ, on all visible GPUs (CUDA_VISIBLE_DEVICES). 8 worker processes per GPU (the 490 h run's
# calibrated setting, ~4 clips/s per A100 with Canary 10-beam), 16 cpus per GPU (8 workers x 2 threads, measured).
# Worker w of this job takes clips (J*W+w)::(NJ*W) of audio.csv, W = 8 x GPUs; every job of a language must use the
# same GPU count. Resumable: rerun the same J/NJ after a kill.
#   PLANG=Maithili J=0 NJ=4 bash scripts/02_asr.sh            (2 GPUs, 32 CPUs, 160 GB RAM, up to 5 h per quarter pool)
cd "$(dirname "$0")/.." && source scripts/env.sh || exit 1
need PLANG J NJ; known_language "$PLANG"
LOG=$P1_LOG_DIR/${PLANG,,}; mkdir -p "$LOG"
visible_gpus
IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
NG=${#GPUS[@]}; W=$((8*NG)); pids=()
echo "GPUs: ${GPUS[*]}  workers: $W"
for w in $(seq 0 $((W-1))); do
  CUDA_VISIBLE_DEVICES=${GPUS[$((w % NG))]} python -u -m src.asr.asr --language "$PLANG" --k $((J*W+w)) --n $((NJ*W)) \
    > "$LOG/asr_${J}_w$w.log" 2>&1 &
  pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
[ $fail = 0 ] || echo "FAIL: a worker failed; see $LOG/asr_${J}_w*.log" >&2
echo "exit $fail $(date)"; exit $fail
