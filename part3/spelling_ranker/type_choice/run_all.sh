#!/bin/bash
# Tag the held-out splits (top 3 types per word), build the held-out decisions and the confusion table, then the
# training-split decisions.   PY=<python with torch+transformers> CORPUS=<gemma_v1.jsonl.gz> REPO=<rime checkout> \
#   TAGGER_DIR=<V2_s1234> bash run_all.sh        (tag.py reads TAGGER_DIR; outputs land next to this script)
set -e
cd "$(dirname "$0")"
export PYTHONPATH=$REPO HF_HUB_OFFLINE=1
$PY tag.py $CORPUS tagged_heldout.jsonl dev,test_in,test_b,test_c > tag.log 2>&1
$PY build.py top3 $CORPUS tagged_heldout.jsonl choices_heldout.jsonl table.json > build_heldout.log 2>&1
$PY build.py table $CORPUS table.json choices_train.jsonl train 4 > build_train.log 2>&1
