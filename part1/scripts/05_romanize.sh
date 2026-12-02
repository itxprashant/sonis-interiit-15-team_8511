#!/bin/bash
# GPU: romanization label pass PASS (1 or 2) for language PLANG, slice J of NJ. One vLLM server (Gemma-4-31B-it, bf16)
# per visible GPU, each fed by config.ROMANIZE_CLIENTS_PER_GPU label clients (python -m src.post_asr.romanize --label),
# so the words are split over NJ x ngpus x clients slices. Resumable: rerun the same slice to finish skipped words.
# Needs <P1_WORK_DIR>/<language>/romanize/vocab.tsv (pass 1: STAGE=romanize_prepare) or targets.tsv (pass 2: STAGE=romanize_targets).
#   PLANG=Maithili PASS=1 J=0 NJ=2 bash scripts/05_romanize.sh  (4 GPUs of 80 GB, 16 CPUs, 480 GB RAM per slice)
cd "$(dirname "$0")/.." && source scripts/env.sh || exit 1
need PLANG PASS J NJ; known_language "$PLANG"
case "$PASS" in 1|2) ;; *) echo "FAIL: PASS must be 1 or 2, got '$PASS'" >&2; exit 2 ;; esac
L=${PLANG,,}; R=$P1_WORK_DIR/$L/romanize; LOG=$P1_LOG_DIR/$L/romanize; mkdir -p $LOG
C=$(python -c "from include import config as C; print(C.ROMANIZE_CLIENTS_PER_GPU)")
SNAP=$(python -c "from include import config as C; print(C.GEMMA['path'])")
VPY=$(python -c "from include import config as C; print(C.GEMMA['vllm_python'])")   # P1_VLLM_PYTHON
SRC=$R/$([ "$PASS" = 1 ] && echo vocab.tsv || echo targets.tsv)
for f in "$SNAP/config.json" "$SRC"; do [ -e "$f" ] || { echo "FAIL: missing $f"; exit 1; }; done
command -v "$VPY" >/dev/null || { echo "FAIL: vLLM python $VPY not found (set P1_VLLM_PYTHON)"; exit 1; }

# CUDA_VISIBLE_DEVICES may list GPU UUIDs; vLLM wants numeric indices
mapfile -t UUIDS < <(echo "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep .)
G=${#UUIDS[@]}; [ "$G" -ge 1 ] || { echo "FAIL: no GPU visible"; exit 1; }
idx() { nvidia-smi --query-gpu=uuid --format=csv,noheader | grep -n -i "$1" | head -1 | cut -d: -f1; }
CACHE=$P1_WORK_DIR/cache; mkdir -p $CACHE
export VLLM_CACHE_ROOT=$CACHE/vllm TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor TRITON_CACHE_DIR=$CACHE/triton
NS=$((NJ * G * C)); spids=(); pids=()
for g in $(seq 0 $((G - 1))); do
  u=${UUIDS[$g]}; [[ "$u" == *GPU-* ]] && i=$(( $(idx "$u") - 1 )) || i=$u
  PORT=$((18500 + 100 * PASS + 8 * J + g))
  # the server runs in the vLLM environment (requirements-vllm.txt); P1_VLLM_SETUP: optional site file for it
  ( set +u; [ -n "${P1_VLLM_SETUP:-}" ] && source "$P1_VLLM_SETUP"
    export PATH="$(dirname "$(command -v "$VPY")"):$PATH" CUDA_VISIBLE_DEVICES=$i XDG_CACHE_HOME=$CACHE PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
    exec "$VPY" tools/serve_gemma.py serve "$SNAP" \
      --host 127.0.0.1 --port $PORT --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 \
      --served-model-name gemma --trust-remote-code --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' \
  ) > $LOG/vllm_p${PASS}_j${J}_g$g.log 2>&1 &
  spids+=($!)
  echo "GPU $u -> index $i, port $PORT"
done
for g in $(seq 0 $((G - 1))); do
  PORT=$((18500 + 100 * PASS + 8 * J + g))
  for t in $(seq 1 120); do curl -s http://127.0.0.1:$PORT/v1/models >/dev/null && break; sleep 10; done
  curl -s http://127.0.0.1:$PORT/v1/models >/dev/null || { echo "FAIL: server on GPU $g did not start"; kill ${spids[@]}; exit 1; }
  for c in $(seq 0 $((C - 1))); do
    S=$(( (J * G + g) * C + c ))
    python -u -m src.post_asr.romanize --language "$PLANG" --label $PASS --k $S --n $NS \
      --base-url http://127.0.0.1:$PORT/v1 > $LOG/label_p${PASS}_$S.log 2>&1 &
    pids+=($!)
  done
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
kill ${spids[@]} 2>/dev/null
missed=$(grep -h "missed ->" $LOG/label_p${PASS}_*.log | awk '{s+=$(NF-2)} END {print s+0}')
echo "pass $PASS job $J/$NJ: client failures $fail, words missed (all jobs so far) $missed  $(date)"
exit $fail
