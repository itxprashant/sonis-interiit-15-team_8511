#!/bin/bash
# dx_nb_variant.sh <arm> <base folder> <init delta file> <extra env (comma list)>: one more Bhojpuri-free E4-recipe variant: smoke now, training held until <init> exists and is complete.
A=$1; BASE=$2; INIT=$3; EXTRA=$4
F=${ROOT:?set ROOT to the project root}/t1_bench/runs; EW=$F/data_exp_20261201_claude_E; W=$EW/$A; LOG=$EW/nb_variant_$A.log
say() { echo "$(date -Is) $*" >> $LOG; }
rq() { for i in $(seq 1 600); do out=$("$@" 2>&1) && { echo "$out"; return 0; }; say "submission refused: $out"; sleep 60; done; return 1; }
mkdir -p $W/logs; for l in code:$EW/code_nb data:$EW/data2 ref_cache:$F/data_exp_20261201_claude_bho/run/ref_cache target_cache:$F/data_exp_20261201_claude_bho/run/target_cache; do ln -sfn "${l#*:}" "$W/${l%%:*}"; done
V="EXPRESSO_WORK=$W,E_ARM=$A,E_E4=1,E_INIT=$INIT,E_STEPS=2000,E_EPOCHS=1,E_TAG_ONLY=0.5,E_EMO_W=2.5,E4_TARGET=0.4,E4_EMO_W=2,E4_CE_W=0.2,E4_EXCLUDE=$EW/data2_read_panel_overlap.json,DX_SPK=1,DX_SPK_P=0,DX_SPK_E=2.0,DX_SPK_W=2.0,E_NO_BHO=1,E_BASE=$BASE,$EXTRA"
S=$(rq "${SUBMIT:?batch submit command}" -q "${QUEUE:?set QUEUE}" -N ${A}_smk -o $W/logs -l select=1:ncpus=8:ngpus=1:mem=48gb -l walltime=00:30:00 -v "$V,EXPRESSO_PHASE=smoke,E_GPUS=1" $W/code/job_dx_e.sh); say "smoke $S"
J=$(rq "${SUBMIT:?batch submit command}" -q "${QUEUE:?set QUEUE}" -h -N $A -o $W/logs -W depend=afterok:$S -l select=1:ncpus=28:ngpus=4:mem=180gb -l walltime=04:00:00 -v "$V,EXPRESSO_PHASE=teacher,E_GPUS=4,E_MINUTES=220,E_WALL=04:00:00,DX_Q=high" $W/code/job_dx_e.sh); say "train (held) $J"
while [ ! -s $INIT ]; do sleep 60; done
a=$(stat -c %s $INIT); sleep 60; b=$(stat -c %s $INIT); while [ "$a" != "$b" ]; do a=$b; sleep 60; b=$(stat -c %s $INIT); done
say "init found: releasing $J: $("${RELEASE:?batch release command}" -h u $J 2>&1)"
