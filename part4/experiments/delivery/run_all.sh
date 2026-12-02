#!/bin/sh
# Delivery experiment: build the known-truth sets, measure, report (CPU, about 30 min). Needs FLEURS at the pinned
# revision: run experiments/pronunciation/setup.sh first (it downloads it), or set FLEURS_DIR yourself.
set -e
X=$(cd "$(dirname "$0")" && pwd); cd "$X"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
export FLEURS_DIR=${FLEURS_DIR:-$X/../pronunciation/data_cache/fleurs/parquet-data}
mkdir -p results data
P=${PYTHON:-python3.11}
$P build.py        # data/manifest.csv must come out identical to the committed one
$P evaluate.py     # results/summary.txt   (pace ranking, norms, pause setting chosen on DEV)
$P evaluate2.py    # results/summary2.txt  (silence robustness; rise definition and threshold chosen on DEV)
