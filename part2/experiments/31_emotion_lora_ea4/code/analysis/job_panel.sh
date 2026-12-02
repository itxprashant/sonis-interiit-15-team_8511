#!/bin/bash
# resources: 10 CPUs, 1 GPU, 80gb RAM
# time limit: 01:15:00
# Copy of the team's job_dx_one.sh: one shard of dx_neutral_panel.py; W = my work folder, C = code folder (env DX_WORK, DX_CODE).
set -eo pipefail
R=${ROOT:?set ROOT to the project root}
T=$R/t1_bench
E=$T/runs/b1_expanded_20261129_g4CHMm
J=$T/runs/b1_joint_20261130_afshz68l
W=${DX_WORK:?}
C=${DX_CODE:?}
source "$R/t1_omnivoice_lora/jobs/env.sh"
export LD_LIBRARY_PATH="<CONDA>/envs/t2parler/lib/python3.13/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$T/runs/b1_delivery_panel_20261130_PSYjMY:$T/runs/b1_final_listen_20261129_qYHfwH:$C:$J/code:$E/code:$T/runs/b1_pitch_b4_20261129_PrIANM/code:$T/runs/emo_f0_v3b_20261128/code:$T/emo_eval/sprint_20261124_v1:$T/p2:$T/p2/py:${PYTHONPATH:-}"
export PLANNER_EMOTIONS=neutral,happy,angry,sad PLANNER_GRID=64 PLANNER_ENCODER=gemma-3-270m-it
export B1_JOINT_REF_CACHE="$W/ref_cache" DX_SYSTEMS="${DX_SYSTEMS:?}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 FRAME_TAG_NORM=1.0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset NO_FRAME_TAG B1_SPLIT_MLP
mkdir -p "$W/logs"
cd "$W"
python -c "import dx_e_load, dx_neutral_panel; print('loader', dx_e_load.__file__, 'panel', dx_neutral_panel.__file__)"
python -u "$C/dx_neutral_panel.py" "$W" "${DX_RANK:-0}" "${DX_WORLD:-1}" > "$W/logs/panel_${JOB_ID}.log" 2>&1
echo "Finished $(date -Is)"
