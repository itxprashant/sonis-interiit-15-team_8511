#!/bin/sh
# One-time setup for the pronunciation research scripts (run from anywhere).
# The scripts were run in a workspace where the package was a folder called TTSCOMP next to them; this
# recreates that layout with links, so every script runs byte-for-byte as it produced the reported numbers.
set -e
X=$(cd "$(dirname "$0")" && pwd); cd "$X"
ln -sfn ../.. TTSCOMP                                   # the package (repo root)
ln -sfn ../../PART_FOUR_DATASET PART_FOUR_DATASET       # our Part 4 test set (D3)
[ -d PART_4_DS_full ] || echo "NOTE: put PART_4_DS_full/ (the full Part 4 set, main branch of this repo) here for T1 human rows"
mkdir -p data_cache/fleurs/parquet-data/hi_in data_cache/fleurs/parquet-data/ta_in
for d in pronunciation_baseline_unseen pronunciation_data_v2 pronunciation_phoneme_tamil_v2; do
  mkdir -p $d/data; ln -sfn ../../data_cache/fleurs $d/data/fleurs
done
# FLEURS parquet at the pinned revision (google/fleurs @ 70bb2e84, CC-BY-4.0)
for f in hi_in/test ta_in/test hi_in/validation ta_in/validation; do
  out=data_cache/fleurs/parquet-data/$f-00000-of-00001.parquet
  [ -s "$out" ] || curl -sSL --retry 5 -o "$out" "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84/parquet-data/$f-00000-of-00001.parquet"
done
# Kathbath validation parquet at the pinned revision (ai4bharat/Kathbath @ 5b9e9284, CC-BY-4.0) into the HF cache
../../pronunciation/.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('ai4bharat/Kathbath', repo_type='dataset', revision='5b9e92849222026d9141acba4e8434fe816396bf',
                  allow_patterns=['hindi/valid-*', 'tamil/valid-*'])"
# output folders the scripts write into (not all scripts create them)
for d in pronunciation_*/; do mkdir -p "$d/results"; done
mkdir -p pronunciation_audio_errors/data/audio pronunciation_baseline_unseen/data/wav pronunciation_data_v2/data/wav \
         pronunciation_data_v2/data/tts pronunciation_phase7_validate/data
echo "setup done"
