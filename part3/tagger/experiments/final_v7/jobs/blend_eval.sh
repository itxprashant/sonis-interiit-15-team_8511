#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 03:00:00
# Blend B_s4 with a warm-started run at several alphas, then run the regression suite and the text bench (SETS) on each blend.
#   OTHER   the warm-started checkpoint (.pt)   NAME   a short name (folders runs/blend_<NAME>_aXXX, regress/blend_<NAME>_aXXX)
#   ALPHAS  '+'-joined (default 0.3+0.5+0.7)    SETS   as eval/jobs/sets.sh (default clean:test+clean:validation+devr:hold)
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" || exit 1
: "${OTHER:?OTHER=<ckpt.pt>}" "${NAME:?NAME=<short name>}"
RIME=${RIME:-$CLUSTER_ROOT}; cd "$RIME" || exit 1
BASE_CKPT=${BASE_CKPT:-$W/final_v7/runs/B_s4/ckpt_30000.pt}; ALPHAS=${ALPHAS:-0.3+0.5+0.7}
export SETS=${SETS:-clean:test+clean:validation+devr:hold}
source /etc/profile.d/modules.sh 2>/dev/null || true
for al in ${ALPHAS//+/ }; do
  tag=blend_${NAME}_a$(printf "%03d" $(python3 -c "print(round($al*100))")); out=$W/final_v7/runs/$tag
  echo "==== $tag $(date +%T)"
  PYTHONPATH=$RIME ${PY:-$TORCH_PY} -m tagger.experiments.final_v7.blend --base $BASE_CKPT --other $OTHER --alpha $al --out $out || { echo "!!!! blend $al FAILED"; continue; }
  env TAG=$tag TAGGER=$out/ckpt_blend.pt bash "$CLUSTER_ROOT/tagger/tests/regress/job.sh" || echo "!!!! regress $tag FAILED"
  env TAGGER_DIR=$out/ckpt_blend.pt PREFIX=tg_$tag bash "$CLUSTER_ROOT/eval/jobs/sets.sh" || echo "!!!! sets $tag FAILED"
done
date
