#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 04:00:00
# Train the arms in ARMS (names from ../arms.tsv joined by '+') one after another on one A100, then score each on eval validation:
# the arm's labels_tagger.json -> runner stages xlit e2e, run regex e2e, score (OUT_DIR = runs/<arm>/eval). SMOKE=1: 20 steps, no save.
#   submit -v ARMS=e1_v14_v1+e1_v16_v5 tagger/experiments/two_level/jobs/train.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
set -o pipefail
W=${W:-/path/to/workdir/member_a}; R=/path/to/workdir; A=$R/member_b
D=$W/tagger_v5/data; RUNS=$W/tagger_v5/runs; BASE=$W/holy_out/v5_val_base
cd "$W/rime"
PY=${PY:-$A/envs/eval/bin/python}
export ENCODER=${ENCODER:-$A/models/muril-base-cased} MLM=${MLM:-$A/models/muril-base-cased} XLIT_DIR=${XLIT_DIR:-$A/models/indicxlit}
export TAGGER_DIR=${TAGGER_DIR:-$A/rime-train/out/models/v1/models/V2_s1234} SET=clean SPLIT=validation
C=$W/cache; mkdir -p $C/tmp $RUNS
export TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton XDG_CACHE_HOME=$C/xdg TMPDIR=$C/tmp HF_HOME=$C/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$W/rime OMP_NUM_THREADS=8
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; echo "sha $(cat .synced_sha 2>/dev/null) ARMS=$ARMS"
for arm in ${ARMS//+/ }; do
  line=$(awk -F'\t' -v a=$arm '$1==a' tagger/experiments/two_level/arms.tsv)
  [ -z "$line" ] && { echo "!!!! no arm $arm in arms.tsv"; continue; }
  IFS=$'\t' read -r name scheme train steps alpha extra <<< "$line"
  spec=$(echo "$train" | tr ',' '\n' | sed "s#^#$D/#" | paste -sd,)
  O=$RUNS/$arm; mkdir -p $O/eval; echo "==== train $arm $(date +%T)"
  $PY -u -m tagger.experiments.two_level.train --arm $arm --scheme $scheme --train $spec --dev $D/${DEV:-v5_dev.jsonl} \
     --items $BASE/items.json --out $O --steps $steps --alpha $alpha ${SMOKE:+--smoke} $extra 2>&1 | grep -v Warning || { echo "!!!! train $arm FAILED"; continue; }
  cp $BASE/items.json $O/eval/; cp $O/labels_tagger.json $O/eval/
  for st in "xlit e2e" "run regex e2e" "score"; do
    echo "==== $arm $st $(date +%T)"
    OUT_DIR=$O/eval $PY -u -m eval.runner.bench $st > $O/eval/log_${st// /_}.txt 2>&1 || echo "!!!! $arm $st FAILED"
  done
  grep -A6 "^| system" $O/eval/REPORT.md | head -6
done
date
