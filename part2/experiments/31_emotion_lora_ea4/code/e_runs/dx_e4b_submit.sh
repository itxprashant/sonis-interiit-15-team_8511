#!/bin/bash
# E4b = E4 continued for 2,000 more updates from E4's final delta with the cross-entropy to the real neutral words 2.5x (E4_CE_W 0.5) to keep CER down at full strength. smoke (debug, 1 GPU) then training (high, 4 GPUs).
F=${ROOT:?set ROOT to the project root}/t1_bench/runs; EW=$F/data_exp_20261201_claude_E; W=$EW/e4b; LOG=$EW/e4b_submit.log
V="EXPRESSO_WORK=$W,E_ARM=e4b,E_E4=1,E_INIT=$EW/e4/e4/delta.pt,E_STEPS=2000,E_EPOCHS=1,E_TAG_ONLY=0.5,E_EMO_W=2.5,E4_TARGET=0.4,E4_EMO_W=2,E4_CE_W=0.5,E4_EXCLUDE=$EW/data2_read_panel_overlap.json,DX_SPK=1,DX_SPK_P=0,DX_SPK_E=2.0,DX_SPK_W=2.0"
rq() { for i in $(seq 1 480); do out=$("$@" 2>&1) && { echo "$out"; return 0; }; echo "$(date -Is) submission refused: $out" >> $LOG; sleep 60; done; return 1; }
S=$(rq "${SUBMIT:?batch submit command}" -q "${QUEUE:?set QUEUE}" -N dx_e4b_smk -o $W/logs -l select=1:ncpus=8:ngpus=1:mem=48gb -l walltime=00:30:00 -v "$V,EXPRESSO_PHASE=smoke,E_GPUS=1" $W/code/job_dx_e.sh); echo "$(date -Is) smoke $S" >> $LOG
T=$(rq "${SUBMIT:?batch submit command}" -q "${QUEUE:?set QUEUE}" -N dx_e4b -o $W/logs -W depend=afterok:$S -l select=1:ncpus=28:ngpus=4:mem=180gb -l walltime=04:00:00 -v "$V,EXPRESSO_PHASE=teacher,E_GPUS=4,E_MINUTES=220,E_WALL=04:00:00,DX_Q=high" $W/code/job_dx_e.sh); echo "$(date -Is) train $T" >> $LOG
