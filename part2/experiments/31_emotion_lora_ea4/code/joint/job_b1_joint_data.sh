#!/bin/bash
# resources: 16 CPUs, 1 GPU, 160gb RAM
# time limit: 01:30:00
set -euo pipefail
R=${ROOT:?set ROOT to the project root}
T=$R/t1_bench
W=${JOINT_WORK:?}
E=${EXPANDED_WORK:-$T/runs/b1_expanded_20261129_g4CHMm}
F=$T/runs/b1_pitch_b4_20261129_PrIANM
source "$R/t1_omnivoice_lora/jobs/env.sh"
export PYTHONPATH="$W/code:$F/code:$T/runs/emo_f0_v3b_20261128/code:$T/p2:$T/p2/py:${PYTHONPATH:-}"
export PLANNER_EMOTIONS=neutral,happy,angry,sad PLANNER_GRID=64 PLANNER_ENCODER=gemma-3-270m-it
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u "$W/code/b1_joint_data.py" prepare "$E" "$W/data" --workers "${JOINT_DATA_WORKERS:-12}"
