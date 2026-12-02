#!/bin/bash
# resources: 20 CPUs, 4 GPUs, 160gb RAM
# time limit: 01:55:00
set -eo pipefail
R=${ROOT:?set ROOT to the project root}
T=$R/t1_bench
W=${JOINT_WORK:?}
E=${EXPANDED_WORK:-$T/runs/b1_expanded_20261129_g4CHMm}
stage=${JOINT_STAGE:?}
case "$stage" in
    stage1|stage2|smoke|smoke_init) ;;
    *) echo "Unknown joint stage: $stage" >&2; exit 2 ;;
esac

# Native OmniVoice uses cuda:0. Pin the physical device before Python imports torch.
if [[ ${1:-} == rank ]]; then
    IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?}"
    [[ ${#devices[@]} == 4 && ${WORLD_SIZE:?} == 4 ]]
    export CUDA_VISIBLE_DEVICES="${devices[${LOCAL_RANK:?}]}"
    phase=$stage
    opts=()
    if [[ $stage == smoke_init ]]; then
        phase=smoke
        opts+=(--smoke-init)
    fi
    exec python -u "$W/code/b1_joint_train.py" "$phase" --source "$E" --work "$W" --minutes 91 "${opts[@]}"
fi

source "$R/t1_omnivoice_lora/jobs/env.sh"
export PYTHONPATH="$W/code:$E/code:$T/runs/b1_pitch_b4_20261129_PrIANM/code:$T/runs/emo_f0_v3b_20261128/code:$T/emo_eval/sprint_20261124_v1:$T/p2:$T/p2/py:${PYTHONPATH:-}"
export PLANNER_EMOTIONS=neutral,happy,angry,sad PLANNER_GRID=64 PLANNER_ENCODER=gemma-3-270m-it
export B1_JOINT_REF_CACHE="$W/ref_cache"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 FRAME_TAG_NORM=1.0
unset NO_FRAME_TAG B1_SPLIT_MLP
mkdir -p "$W/$stage" "$W/logs"
exec >> "$W/logs/${stage}_${JOB_ID:?}.log" 2>&1
exec 9>"$W/$stage/launch.lock"
flock -n 9 || { echo "Stage $stage already has an active launcher"; exit 1; }
[[ -s "$W/data/joint_data.json" && -s "$W/code/b1_joint_train.py" ]]
on_complete() {
    case "$stage" in
        stage1) next_stage=smoke ;;
        smoke) next_stage=stage2 ;;
        stage2) next_stage=stage2_eval ;;
        *) return 0 ;;
    esac
    python "$W/code/b1_joint_dispatch.py" "$W" "$next_stage" --after "$JOB_ID"
}
if [[ -s "$W/$stage/done.json" ]]; then on_complete; exit 0; fi
if [[ $stage == stage2 || $stage == smoke ]]; then
    [[ -s "$W/stage1/done.json" ]] || { echo "Missing completed Stage 1"; exit 1; }
fi
if [[ $stage == stage2 ]]; then
    [[ -s "$W/smoke/done.json" ]] || { echo "Missing checkpoint-handoff gradient smoke"; exit 1; }
fi
echo "Starting $stage $JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?}"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,uuid,memory.total --format=csv
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,uuid,utilization.gpu,memory.used --format=csv -l 20 > "$W/logs/gpu_${stage}_${JOB_ID}.csv" &
gpu_monitor=$!
trap 'kill "$gpu_monitor" 2>/dev/null || true' EXIT
rc=0
python -m torch.distributed.run --standalone --nproc-per-node=4 --no-python bash "$W/code/job_b1_joint.sh" rank || rc=$?
if [[ $rc == 0 && -s "$W/$stage/done.json" ]]; then
    echo "$stage complete"
    on_complete
    exit 0
fi

# torchrun wraps a deliberate worker exit 75 in ChildFailedError. A fresh
# durable checkpoint marker for this batch allocation distinguishes it from a crash.
pause="$W/$stage/paused_${JOB_ID}.json"
if [[ ( $stage != stage1 && $stage != stage2 ) || ! -s $pause ]]; then
    echo "$stage ended without a completion or pause marker (torchrun exit $rc)" >&2
    exit 1
fi
step=$(python -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["step"]))' "$pause")
if (( step <= ${JOINT_PARENT_STEP:-0} )); then echo "Resume made no progress: $step" >&2; exit 1; fi
next=$(python "$W/code/b1_joint_dispatch.py" "$W" "$stage" --after "$JOB_ID" --step "$step")
echo "Checkpoint at $step, continuation $next"
