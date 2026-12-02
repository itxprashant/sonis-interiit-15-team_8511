#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 01:00:00
# Ensemble specs over trained members: MEMBERS ('+'-joined ckpt paths), OUT (dir), DEV. Writes vote.json, linear.json, combiner.pt, fit.json
# (tagger/experiments/final_v7/ensemble_fit.py). Then evaluate each spec as a tagger: TAGGER_DIR=$OUT/vote.json eval/jobs/sets.sh.
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || exit 1
: "${MEMBERS:?MEMBERS=a.pt+b.pt}" "${OUT:?OUT=<dir>}"
RIME=${RIME:-$CLUSTER_ROOT}; cd "$RIME" || exit 1
cache_env inductor triton xdg tmp hf mpl
source /etc/profile.d/modules.sh 2>/dev/null || true; module load cuda/13.0 2>/dev/null || true
source $CONDA_SH; conda activate $CONDA_MAIN_ENV; source $TRAINER_VENV/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$RIME
python -u -m tagger.experiments.final_v7.ensemble_fit --members "${MEMBERS//+/,}" --dev "${DEV:-$W/final_v7/data_c2f/v5dev.jsonl}" --out "$OUT" \
  || { echo "!!!! ensemble_fit FAILED"; exit 1; }
ls -la "$OUT"; date
