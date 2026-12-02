#!/bin/bash
# resources: 8 CPUs, 1 GPU, 48gb RAM
# time limit: 00:40:00
set -eo pipefail
R=${ROOT:?set ROOT to the project root}
source "$R/t1_omnivoice_lora/jobs/env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
V=$R/t1_bench/runs/data_exp_20261201_claude_bho/run/eval/audio_emopanel
M=${WORK:?set WORK}
python -u $M/e2v_score.py $M/e2v_scores.json plain=$V/plain bench_EA4BP_100=$V/EA4BP_100 bench_EA4BP_100g1=$V/EA4BP_100g1 bench_EA4BP_100g2=$V/EA4BP_100g2 bench_EA4H_100=$V/EA4H_100 bench_EA4H_100g1=$V/EA4H_100g1 bench_EA4H_100g2=$V/EA4H_100g2 agop_EA4BP_100=$M/panel_agop_bp/eval/audio_emopanel/EA4BP_100 agop_EA4H_100=$M/panel_agop_h/eval/audio_emopanel/EA4H_100
echo "Finished $(date -Is)"
