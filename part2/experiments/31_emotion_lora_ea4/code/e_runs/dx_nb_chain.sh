#!/bin/bash
# dx_nb_chain.sh <a|c> <base checkpoint folder>   (2 Dec 2026, agent 1) Bhojpuri-free E1 recipe -> E4 recipe on one base (a = a_gop-30000, c = c3-50000; later the baseline twin).
# Stage 1 = the E1 recipe (whole-data epochs, 2-epoch cosine) of which only epoch 1 is used (delta_ep1.pt, as E4 started from E1's epoch 1); the job is deleted once that file is complete.
# Stage 2 = the E4 recipe (2,000 updates) from stage 1's delta_ep1.pt, released from a hold when that file exists.   All jobs are retried while the per-user queue limit refuses.
tag=$1; BASE=$2
F=${ROOT:?set ROOT to the project root}/t1_bench/runs; EW=$F/data_exp_20261201_claude_E; LOG=$EW/nb_chain_$tag.log
A1=e${tag}1; A4=e${tag}4; W1=$EW/$A1; W4=$EW/$A4
say() { echo "$(date -Is) $*" >> $LOG; }
rq() { for i in $(seq 1 600); do out=$("$@" 2>&1) && { echo "$out"; return 0; }; say "submission refused: $out"; sleep 60; done; return 1; }
for W in $W1 $W4; do mkdir -p $W/logs; for l in code:$EW/code_nb data:$EW/data2 ref_cache:$F/data_exp_20261201_claude_bho/run/ref_cache target_cache:$F/data_exp_20261201_claude_bho/run/target_cache; do ln -sfn "${l#*:}" "$W/${l%%:*}"; done; done
COMMON="E_NO_BHO=1,E_BASE=$BASE"
V1="EXPRESSO_WORK=$W1,E_ARM=$A1,E_FULL=1,E_HI_REPEAT=2,E_EPOCHS=2,E_EMO_W=2.5,E_TAG_ONLY=0.7,DX_SPK=0,$COMMON"
V4="EXPRESSO_WORK=$W4,E_ARM=$A4,E_E4=1,E_INIT=$W1/$A1/delta_ep1.pt,E_STEPS=2000,E_EPOCHS=1,E_TAG_ONLY=0.5,E_EMO_W=2.5,E4_TARGET=0.4,E4_EMO_W=2,E4_CE_W=0.2,E4_EXCLUDE=$EW/data2_read_panel_overlap.json,DX_SPK=1,DX_SPK_P=0,DX_SPK_E=2.0,DX_SPK_W=2.0,$COMMON"
S1=$(rq "${SUBMIT:?batch submit command}" -q "${QUEUE:?set QUEUE}" -N nb${tag}1_smk -o $W1/logs -l select=1:ncpus=8:ngpus=1:mem=48gb -l walltime=00:30:00 -v "$V1,EXPRESSO_PHASE=smoke,E_GPUS=1" $W1/code/job_dx_e.sh); say "stage1 smoke $S1"
T1=$(rq "${SUBMIT:?batch submit command}" -q "${QUEUE:?set QUEUE}" -N nb${tag}1 -o $W1/logs -W depend=afterok:$S1 -l select=1:ncpus=28:ngpus=4:mem=180gb -l walltime=06:00:00 -v "$V1,EXPRESSO_PHASE=teacher,E_GPUS=4,E_MINUTES=340,E_WALL=06:00:00,DX_Q=high" $W1/code/job_dx_e.sh); say "stage1 train $T1"
S4=$(rq "${SUBMIT:?batch submit command}" -q "${QUEUE:?set QUEUE}" -N nb${tag}4_smk -o $W4/logs -l select=1:ncpus=8:ngpus=1:mem=48gb -l walltime=00:30:00 -v "$V4,EXPRESSO_PHASE=smoke,E_GPUS=1" $W4/code/job_dx_e.sh); say "stage2 smoke $S4"
T4=$(rq "${SUBMIT:?batch submit command}" -q "${QUEUE:?set QUEUE}" -h -N nb${tag}4 -o $W4/logs -W depend=afterok:$S4 -l select=1:ncpus=28:ngpus=4:mem=180gb -l walltime=04:00:00 -v "$V4,EXPRESSO_PHASE=teacher,E_GPUS=4,E_MINUTES=220,E_WALL=04:00:00,DX_Q=high" $W4/code/job_dx_e.sh); say "stage2 train (held) $T4"
D1=$W1/$A1/delta_ep1.pt
while [ ! -s $D1 ]; do sleep 60; done
a=$(stat -c %s $D1); sleep 60; b=$(stat -c %s $D1)
while [ "$a" != "$b" ]; do a=$b; sleep 60; b=$(stat -c %s $D1); done
say "found $D1 ($b bytes): releasing $T4 and deleting $T1"
say "$("${RELEASE:?batch release command}" -h u $T4 2>&1) | $("${CANCEL:?batch cancel command}" $T1 2>&1)"
sleep 600
st=$("${STATUS:?batch status command}" -x $T4 2>/dev/null | tail -1 | awk '{print $5}'); if [ "$st" = "Q" ]; then say "stage 2 still queued after 10 minutes: $("${MOVE:?batch move command}" "${QUEUE:?set QUEUE}" $T4 2>&1)"; fi
say "chain $tag done"
