#!/bin/bash
# resources: 16 CPUs, 4 GPUs, 160gb RAM
# time limit: 01:30:00
set -eo pipefail
R=${ROOT:?set ROOT to the project root}
T=$R/t1_bench
W=${JOINT_WORK:?}
E=${EXPANDED_WORK:-$T/runs/b1_expanded_20261129_g4CHMm}
stage=${JOINT_EVAL_STAGE:?}
test "$stage" = stage1 || test "$stage" = stage2
source "$R/t1_omnivoice_lora/jobs/env.sh"
export PYTHONPATH="$W/code:$E/code:$T/runs/b1_pitch_b4_20261129_PrIANM/code:$T/runs/emo_f0_v3b_20261128/code:$T/emo_eval/sprint_20261124_v1:$T/p2:$T/p2/py:${PYTHONPATH:-}"
export PLANNER_EMOTIONS=neutral,happy,angry,sad PLANNER_GRID=64
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export B1_JOINT_REF_CACHE="$W/ref_cache"
test -s "$W/$stage/done.json"
test -s "$W/eval/cases.json"
mkdir -p "$W/logs"
IFS=, read -ra gpu <<< "${CUDA_VISIBLE_DEVICES:?}"
children=()
for i in "${!gpu[@]}"; do
    CUDA_VISIBLE_DEVICES="${gpu[i]}" python -u "$W/code/b1_joint_eval.py" render \
        --source "$E" --work "$W" --stage "$stage" --rank "$i" --world "${#gpu[@]}" \
        > "$W/logs/eval_${stage}_${JOB_ID}_$i.log" 2>&1 &
    children+=("$!")
done
rc=0
for pid in "${children[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
