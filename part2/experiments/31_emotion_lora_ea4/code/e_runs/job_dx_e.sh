#!/bin/bash
# resources: 20 CPUs, 4 GPUs, 160gb RAM
# time limit: 01:55:00
set -eo pipefail
R=${ROOT:?set ROOT to the project root}
T=$R/t1_bench
E=$T/runs/b1_expanded_20261129_g4CHMm
J=$T/runs/b1_joint_20261130_afshz68l
S=$R/data/expresso/read_24k
W=${EXPRESSO_WORK:?}
phase=${EXPRESSO_PHASE:?}

if [[ ${1:-} == rank ]]; then
    IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?}"
    [[ ${#devices[@]} == ${WORLD_SIZE:?} ]]
    export CUDA_VISIBLE_DEVICES="${devices[${LOCAL_RANK:?}]}"
    args=()
    if [[ $phase == smoke ]]; then args+=(--smoke); fi
    exec python -u "$W/code/dx_e_train.py" "${2:?}" --work "$W" --joint "$J" --original "$E" "${args[@]}"
fi

source "$R/t1_omnivoice_lora/jobs/env.sh"
export LD_LIBRARY_PATH="<CONDA>/envs/t2parler/lib/python3.13/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$W/code:$J/code:$E/code:$T/runs/b1_pitch_b4_20261129_PrIANM/code:$T/runs/emo_f0_v3b_20261128/code:$T/emo_eval/sprint_20261124_v1:$T/p2:$T/p2/py:${PYTHONPATH:-}"
export E_ARM=${E_ARM:?} E_EPOCHS=${E_EPOCHS:-2} E_NEUTRAL_ROWS=${E_NEUTRAL_ROWS:-20000} E_EMO_SHARE=${E_EMO_SHARE:-.2} E_EMO_W=${E_EMO_W:-2.5} E_KL_W=${E_KL_W:-1.0} E_SPK_DELTA=${E_SPK_DELTA:-.1} E_GUIDE=${E_GUIDE:-0} E_SCALE=${E_SCALE:-1} E_E4=${E_E4:-0} E_INIT=${E_INIT:-none} E_STEPS=${E_STEPS:-2000} E4_TARGET=${E4_TARGET:-.4} E4_EMO_W=${E4_EMO_W:-4} E4_CE_W=${E4_CE_W:-.2} E4_EXCLUDE=${E4_EXCLUDE:-none} E_RENDER_DIR=${E_RENDER_DIR:-none} E_SVC=${E_SVC:-0} E_SVC_STEPS=${E_SVC_STEPS:-6} E_TAG_ONLY=${E_TAG_ONLY:-.25} E_FULL=${E_FULL:-0} E_HI_REPEAT=${E_HI_REPEAT:-2} E_GPUS=${E_GPUS:-4} E_MINUTES=${E_MINUTES:-93} E_WALL=${E_WALL:-01:55:00}
export PLANNER_EMOTIONS=neutral,happy,angry,sad PLANNER_GRID=64 PLANNER_ENCODER=gemma-3-270m-it
export B1_JOINT_REF_CACHE="$W/ref_cache" DX_SPK=${DX_SPK:-0} DX_SPK_E=${DX_SPK_E:-1.0} DX_SPK_W=${DX_SPK_W:-4.0} DX_SPK_P=${DX_SPK_P:-0.35} DX_STACK_AFTER=${DX_STACK_AFTER:-}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 FRAME_TAG_NORM=1.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset NO_FRAME_TAG B1_SPLIT_MLP
mkdir -p "$W/logs" "$W/data"
exec >> "$W/logs/${phase}_${JOB_ID:?}.log" 2>&1
exec 9>"$W/$phase.lock"
flock -n 9 || { echo "$phase already has an active launch"; exit 1; }
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,uuid,utilization.gpu,memory.used --format=csv -l 20 > "$W/logs/gpu_${phase}_${JOB_ID}.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT

case "$phase" in
    smoke)
        python -m torch.distributed.run --standalone --nproc-per-node=${E_GPUS:-4} --no-python bash "$W/code/job_dx_e.sh" rank "$E_ARM"
        ;;
    teacher|all)
        folder=$W/$E_ARM
        if [[ $phase == all ]]; then
            EXPRESSO_PHASE=smoke python -m torch.distributed.run --standalone --nproc-per-node=${E_GPUS:-4} --no-python bash "$W/code/job_dx_e.sh" rank "$E_ARM"
        fi
        [[ -s $folder/smoke.json ]]
        EXPRESSO_PHASE=teacher python -m torch.distributed.run --standalone --nproc-per-node=${E_GPUS:-4} --no-python bash "$W/code/job_dx_e.sh" rank "$E_ARM"
        if [[ -s $folder/done.json ]]; then
            exit 0
        fi
        pause=$folder/paused_${JOB_ID}.json
        [[ -s $pause ]]
        step=$(python -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["step"]))' "$pause")
        if (( step <= ${EXPRESSO_PARENT_STEP:-0} )); then echo "Continuation made no progress: $step"; exit 1; fi
        receipt=$folder/continuation_${step}.job
        if [[ ! -s $receipt ]]; then
            next=$("${SUBMIT:?batch submit command}" -q ${DX_Q:?queue} -N ${DX_NAME:-dx_e} -o "$W/logs" -W "depend=afterok:$JOB_ID" -l select=1:ncpus=$((8*E_GPUS)):ngpus=$E_GPUS:mem=$((45*E_GPUS))gb -l walltime=$E_WALL \
                -v "EXPRESSO_WORK=$W,EXPRESSO_PHASE=teacher,E_GPUS=$E_GPUS,E_MINUTES=$E_MINUTES,E_WALL=$E_WALL,EXPRESSO_PARENT_STEP=$step,E_ARM=$E_ARM,E_EPOCHS=$E_EPOCHS,E_NEUTRAL_ROWS=$E_NEUTRAL_ROWS,E_EMO_SHARE=$E_EMO_SHARE,E_EMO_W=$E_EMO_W,E_KL_W=$E_KL_W,E_SPK_DELTA=$E_SPK_DELTA,E_GUIDE=$E_GUIDE,E_SCALE=$E_SCALE,E_E4=$E_E4,E_INIT=$E_INIT,E_STEPS=$E_STEPS,E4_TARGET=$E4_TARGET,E4_EMO_W=$E4_EMO_W,E4_CE_W=$E4_CE_W,E4_EXCLUDE=$E4_EXCLUDE,E_RENDER_DIR=$E_RENDER_DIR,E_SVC=$E_SVC,E_SVC_STEPS=$E_SVC_STEPS,E_TAG_ONLY=$E_TAG_ONLY,E_FULL=$E_FULL,E_HI_REPEAT=$E_HI_REPEAT,DX_SPK=${DX_SPK:-0},DX_SPK_E=${DX_SPK_E:-1.0},DX_SPK_W=${DX_SPK_W:-4.0},DX_SPK_P=${DX_SPK_P:-0.35},DX_Q=${DX_Q:?queue}" "$W/code/job_dx_e.sh")
            printf '%s\n' "$next" > "$receipt"
        fi
        ;;
    evaluate)
        export PYTHONPATH="$T/runs/b1_delivery_panel_20261130_PSYjMY:$T/runs/b1_final_listen_20261129_qYHfwH:$PYTHONPATH"
        IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?}"
        pids=()
        for rank in 0 1 2 3; do
            CUDA_VISIBLE_DEVICES=${devices[$rank]} python -u "$W/code/dx_bho_eval.py" evaluate "$W"                 --source "$E" --joint "$J" --rank "$rank" --world 4 > "$W/logs/eval_${rank}_${JOB_ID}.log" 2>&1 &
            pids+=("$!")
        done
        failed=0
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        (( failed == 0 ))
        touch "$W/eval/complete"
        ;;
    *) echo "Unknown Expresso phase: $phase" >&2; exit 2 ;;
esac
