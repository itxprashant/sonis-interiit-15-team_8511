#!/bin/bash
# resources: 8 CPUs, 1 GPU, 48G RAM
# time limit: 00:30:00
# Latency of one fallback reading (one span per call) under each decode setup; see README.md. One json per setup in
# $W/speed, then the comparison table. A setup that fails does not stop the rest.
R=/path/to/workdir; A=$R/member_b; W=$A/fallback_po; PY=$A/envs/eval/bin/python
export PYTHONPATH=$W/rime HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export ODD_SHOTS=26 ODD_STYLE=${ODD_STYLE:-system} ESC_BATCH=1 N=${N:-60} FB_LLM=$R/models/${MODEL:-gemma-4-e4b-it}
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
cd $W/rime; O=$W/speed/${TAG:-s1}; mkdir -p $O; date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
IN="$W/wild_dev.jsonl $W/wild_train.jsonl"; DONE=""
for run in ${RUNS:-base:eager loop:sdpa loop+jump:sdpa loop+jump+tail+static:sdpa fast:sdpa}; do
  m=${run%%:*}; a=${run##*:}; echo "==== $m $a"
  MODE=$m ESC_ATTN=$a $PY -m eval.experiments.fallback_speed.speed $O/${m}_$a.json $IN > $O/${m}_$a.log 2>&1 \
    && DONE="$DONE $O/${m}_$a.json" || echo "FAILED $m $a"
  grep -v "Loading weights" $O/${m}_$a.log | tail -4 | cut -c1-400
done
$PY -m eval.experiments.fallback_speed.speed table $DONE
date
