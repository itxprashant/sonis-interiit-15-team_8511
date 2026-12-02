#!/bin/bash
# Stage-L chain (pre-registered in ../FINAL.md). Run on the cluster login node from $W:
#   bash rime_b/tagger/experiments/attr_v6/jobs/final.sh <arm in arms.tsv> [extra afterok job ids, ':'-joined]
# 1) attribute pass on gemma_v1_rule16 (4 Gemma shards, code in $W/rime, gemma.sh STEPS=attr:rule16)
# 2) train + eval the FINAL arm afterok on all of them (code in RIME, default $W/rime_b), with eval/ and eval_attrs/.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
set -eu
W=/path/to/workdir/member_a; L=$W/tagger_v6/logs; ARM=${1:?arm}; MORE=${2:-}
RIME=${RIME:-$W/rime_b}
G=$W/rime/dataset_generation/data/tagging_v6/jobs/gemma.sh; T=$RIME/tagger/experiments/attr_v6/jobs/train.sh
ids=()
for k in 0 1 2 3; do
  ids+=($(submit -P PROJECT -l walltime=02:30:00 -o $L/L_rule16_$k.out -e $L/L_rule16_$k.err -v STEPS=attr:rule16,SHARD=$k/4 $G))
done
dep=$(IFS=:; echo "${ids[*]}")${MORE:+:$MORE}
submit -P PROJECT -l walltime=02:00:00 -W depend=afterok:$dep -o $L/L_$ARM.out -e $L/L_$ARM.err -v ARMS=$ARM,RIME=$RIME $T
echo "rule16 ${ids[*]} -> $ARM afterok:$dep"
