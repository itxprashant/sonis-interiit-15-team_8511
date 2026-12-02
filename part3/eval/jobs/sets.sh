#!/bin/bash
# resources: 16 CPUs, 1 GPU, 128G RAM
# time limit: 03:00:00
# The text bench on every eval set for one tagger, one set after another on this job's A100 (one job instead of seven: the
# per-user queue cap). Each set is holy.sh with its own OUT_DIR = $W/holy_out/<PREFIX>_<set>_<split>.
#   TAGGER_DIR  the tagger checkpoint (.pt)          PREFIX  folder prefix (e.g. tg_C2_s4)
#   SETS        '+'-joined set:split, default clean:validation+clean:test+devr:hold+handwritten:all+hard:hard+bhojpuri:validation+bhojpuri:test
#   submit -q high -v TAGGER_DIR=$W/final_v7/runs/C2_s4/ckpt_26000.pt,PREFIX=tg_C2_s4 eval/jobs/sets.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
: "${TAGGER_DIR:?TAGGER_DIR=<ckpt.pt>}" "${PREFIX:?PREFIX=<folder prefix>}"
source "$CLUSTER_ROOT/cluster.env" || exit 1
SETS=${SETS:-clean:validation+clean:test+devr:hold+handwritten:all+hard:hard+bhojpuri:validation+bhojpuri:test}
STAGES=${STAGES:-items+tag+xlit:decode+xlit:e2e+run:spans:decode+run:spans:e2e+score}
FAILED=()
for ss in ${SETS//+/ }; do
  set_=${ss%%:*}; split=${ss#*:}; out=$W/holy_out/${PREFIX}_${set_}_${split}
  echo "==== $set_ $split -> $out $(date +%T)"
  env TAGGER_DIR="$TAGGER_DIR" SET="$set_" SPLIT="$split" OUT_DIR="$out" STAGES="$STAGES" bash "$CLUSTER_ROOT/eval/jobs/holy.sh" \
    || { echo "!!!! $set_ $split FAILED"; FAILED+=("$set_:$split"); }
done
echo "failed: ${FAILED[*]:-none}"; date
