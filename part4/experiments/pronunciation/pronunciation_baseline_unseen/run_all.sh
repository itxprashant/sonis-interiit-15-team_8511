#!/bin/sh
# S (our system) on the Hindi rows; IC (IndicConformer baseline) on all rows; then evaluate. Log: run.log
# Tamil S scores are reused from ../pronunciation_phoneme_tamil_v2/results/letters_e1e2.csv (same rows,
# pron_scorer.py = the package's Tamil path, regression-checked to 1e-6).
set -e
export HF_HUB_OFFLINE=1
P=$(pwd)/.venv/bin/python
cd ../TTSCOMP
$P -m pronunciation.score --input_manifest ../pronunciation_baseline_unseen/data/manifest_hindi.csv \
    --output_scores ../pronunciation_baseline_unseen/results/system_hindi.csv &
$P -m baselines.pron_indicconformer_gop --input_manifest ../pronunciation_baseline_unseen/data/manifest.csv \
    --output_scores ../pronunciation_baseline_unseen/results/ic.csv &
wait
cd ../pronunciation_baseline_unseen
$P evaluate.py
echo ALL DONE
