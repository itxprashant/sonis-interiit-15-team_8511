#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 01:00:00
# The sprint's one test-split run (M8). BASE = a holy run on SPLIT=test with items + V2 tag + xlit (v5_test_base, holy.sh
# STAGES=items+tag+xlit:decode+xlit:e2e). For each finished arm in ARMS ('+'-joined): label the test items with its saved model
# (train.py --load), xlit e2e, regex e2e, score -> $W/holy_out/v5_test_<arm>. ARMS may include V2 (BASE's own V2 labels).
#   submit -v ARMS=e2_v5_plus_v1+V2 tagger/experiments/two_level/jobs/test.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
set -o pipefail
W=${W:-/path/to/workdir/member_a}; A=/path/to/workdir/member_b
D=$W/tagger_v5/data; RUNS=$W/tagger_v5/runs; BASE=${BASE:-$W/holy_out/v5_test_base}
cd "$W/rime"
PY=${PY:-$A/envs/eval/bin/python}
export ENCODER=${ENCODER:-$A/models/muril-base-cased} MLM=${MLM:-$A/models/muril-base-cased} XLIT_DIR=${XLIT_DIR:-$A/models/indicxlit}
export TAGGER_DIR=${TAGGER_DIR:-$A/rime-train/out/models/v1/models/V2_s1234} SET=clean SPLIT=test
C=$W/cache; mkdir -p $C/tmp
export TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton XDG_CACHE_HOME=$C/xdg TMPDIR=$C/tmp HF_HOME=$C/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$W/rime OMP_NUM_THREADS=8
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
date; hostname; echo "sha $(cat .synced_sha 2>/dev/null) ARMS=$ARMS BASE=$BASE"
test -f $BASE/items.json -a -f $BASE/xlit_decode.json -a -f $BASE/labels_tagger.json || { echo "!!!! BASE incomplete: $BASE"; exit 1; }
for arm in ${ARMS//+/ }; do
  O=$W/holy_out/v5_test_$arm; mkdir -p $O; echo "==== $arm $(date +%T)"
  cp $BASE/items.json $BASE/xlit_decode.json $O/
  if [ "$arm" = "V2" ]; then cp $BASE/labels_tagger.json $BASE/xlit_e2e.json $O/
  else
    $PY -u -m tagger.experiments.two_level.train --arm $arm --load $RUNS/$arm --dev $D/v5_dev.jsonl --items $O/items.json --out $O/tagger 2>&1 \
      | grep -v Warning || { echo "!!!! predict $arm FAILED"; continue; }
    cp $O/tagger/labels_tagger.json $O/
    OUT_DIR=$O $PY -u -m eval.runner.bench xlit e2e > $O/log_xlit_e2e.txt 2>&1 || { echo "!!!! $arm xlit FAILED"; continue; }
  fi
  for st in "run regex decode" "run regex e2e" "score"; do
    OUT_DIR=$O $PY -u -m eval.runner.bench $st > $O/log_${st// /_}.txt 2>&1 || echo "!!!! $arm $st FAILED"
  done
  echo "scored $arm (REPORT.md in $O)"
done
date
