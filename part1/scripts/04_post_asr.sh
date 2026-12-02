#!/bin/bash
# Stage 4: spelling rules + ByT5 on the drawn clips (src.post_asr.correction), slice J of NJ. Every visible GPU runs WPG
# worker processes (ByT5-small is small, so one A100 holds several), so the clips are split over NJ x ngpus x WPG
# workers. Workers skip clips any earlier worker finished, so a run can be stopped and re-split over more GPUs.
# Needs asr.csv, lid.csv, byt5_draw.csv (scripts/merge.sh does the draw) and weights/byt5_<language>/.
#   PLANG=Maithili J=0 NJ=2 bash scripts/04_post_asr.sh       (4 GPUs, 16 CPUs, 160 GB RAM per slice)
cd "$(dirname "$0")/.." && source scripts/env.sh || exit 1
need PLANG J NJ; known_language "$PLANG"
WPG=${WPG:-4}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
visible_gpus
mapfile -t GPUS < <(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep .)
G=${#GPUS[@]}; [ "$G" -ge 1 ] || { echo "FAIL: no GPU visible"; exit 1; }
N=$((NJ * G * WPG)); LOG=$P1_LOG_DIR/${PLANG,,}/byt5_workers; mkdir -p $LOG
pids=()
for g in $(seq 0 $((G - 1))); do
  for w in $(seq 0 $((WPG - 1))); do
    K=$(( (J * G + g) * WPG + w ))
    CUDA_VISIBLE_DEVICES=${GPUS[$g]} python -u -m src.post_asr.correction --language "$PLANG" --k $K --n $N \
      > $LOG/worker_${K}of${N}.log 2>&1 &
    pids+=($!)
  done
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
[ $fail = 0 ] || echo "FAIL: a worker failed; see $LOG/worker_*.log" >&2
echo "job $J/$NJ: $G GPUs x $WPG workers, failures $fail  $(date)"
exit $fail
