#!/bin/bash
# resources: 10 CPUs, 1 GPU, 80gb RAM
# time limit: 00:50:00
# One shard of a dx evaluation script on one GPU (dry runs). env DX_SCRIPT, DX_RANK, DX_WORLD, DX_SYSTEMS, DX_WORK
# env: DX_WORK (run dir with code/ and eval/), DX_SYSTEMS (comma list 'initial,name=<run dir>,...'), DX_CODE (optional code dir)
set -eo pipefail
R=${ROOT:?set ROOT to the project root}
T=$R/t1_bench
E=$T/runs/b1_expanded_20261129_g4CHMm
J=$T/runs/b1_joint_20261130_afshz68l
W=${DX_WORK:?}
C=${DX_CODE:-$W/code}
source "$R/t1_omnivoice_lora/jobs/env.sh"
export LD_LIBRARY_PATH="<CONDA>/envs/t2parler/lib/python3.13/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$T/runs/b1_delivery_panel_20261130_PSYjMY:$T/runs/b1_final_listen_20261129_qYHfwH:$C:$J/code:$E/code:$T/runs/b1_pitch_b4_20261129_PrIANM/code:$T/runs/emo_f0_v3b_20261128/code:$T/emo_eval/sprint_20261124_v1:$T/p2:$T/p2/py:${PYTHONPATH:-}"
export PLANNER_EMOTIONS=neutral,happy,angry,sad PLANNER_GRID=64 PLANNER_ENCODER=gemma-3-270m-it
export B1_JOINT_REF_CACHE="$W/ref_cache" DX_SYSTEMS="${DX_SYSTEMS:?}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 FRAME_TAG_NORM=1.0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset NO_FRAME_TAG B1_SPLIT_MLP
mkdir -p "$W/logs"
python -u "$C/${DX_SCRIPT:?}" "$W" "${DX_RANK:-0}" "${DX_WORLD:-8}" > "$W/logs/one_${DX_SCRIPT%.py}_${JOB_ID}.log" 2>&1
echo "Finished $(date -Is)"
