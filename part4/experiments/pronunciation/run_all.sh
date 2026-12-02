#!/bin/sh
# Rebuild every pronunciation dev/test set, score every candidate model once, and re-run every study.
# This is the exact chain that regenerated the reported numbers on 28 Nov 2026 (CPU only, ~6 h on an
# Apple-silicon laptop). Run ./setup.sh first. Seeds are fixed inside each script (seed 0; set membership by
# SHA-256 of the item id). One model at a time. Each step prints a CHECK value to compare with the report.
set -e
export HF_HUB_OFFLINE=1
X=$(cd "$(dirname "$0")" && pwd); cd "$X"
P=$X/TTSCOMP/pronunciation/.venv/bin/python
# T1 sources: Tamil FLEURS test + our Tamil speakers (E1/E2; its E3 part needs a rejected model and may fail),
# Hindi FLEURS test + our Hindi speakers
(cd pronunciation_phoneme_tamil_v2 && $P prepare.py || test -s data/manifest_e1e2.csv)
(cd pronunciation_baseline_unseen && $P prepare.py)
# T2: MMS-TTS speaks 150 FLEURS test sentences x (correct, 1 error, 3 errors) per language   CHECK 900 rows
(cd pronunciation_audio_errors && $P synth.py)
# D1, D2 texts, D3, T4 items, T5 (Tamil Kathbath word ID); Kathbath sample; KH (Hindi Kathbath word ID)
(cd pronunciation_data_v2 && $P build.py)                       # CHECK D1 208/308, D3 300, T4 100/100, T5 1,437 items
(cd pronunciation_gop_kathbath && $P fetch_sample.py)
(cd pronunciation_wordid_kathbath && $P build_items.py)         # CHECK 2,101 primary items
(cd pronunciation_data_v2 && $P synth.py)                       # D2 and T4 audio (MMS-TTS)
(cd pronunciation_wordid_kathbath && $P score.py --model phoneme)   # CHECK xnpx word ID 0.895
# Phase 2: every model scores every set once; every checked sound is stored (results/*_sounds.csv.gz)
cd pronunciation_phase2_dump
for x in "ic Tamil" "vak Tamil" "ic Hindi" "vak Hindi"; do
  set -- $x; $P dump.py --ear $1 --lang $2
done
$P dump.py --ear xnpx --lang Hindi --sets D1,D2,D3,T1,T2,T4
$P dump.py --ear mms --lang Tamil
cd "$X"
# Phase 3: model choice, aggregation sweep, categories, post-hoc; speed; phase 6: explanations
(cd pronunciation_phase3_studies && $P studies.py && $P figure.py && $P posthoc.py)   # CHECK 8 lines "OK" in results/summary.txt
(cd pronunciation_phase3e_timing && for x in "xnpx Hindi" "ic Hindi" "vak Hindi" "mms Tamil" "ic Tamil" "vak Tamil"; do set -- $x; $P timing.py --ear $1 --lang $2; done)
(cd pronunciation_phase6_explain && $P explain.py)
(cd pronunciation_phase9_final_vs_baseline && $P final_vs_baseline.py && $P pareto.py)   # final system vs declared baseline, with CIs
# Headline end-to-end: the frozen package on T2 must give one-error AUC Hindi 0.589 / Tamil 0.619
sh pronunciation_phase7_validate/run_b4.sh && cat pronunciation_phase7_validate/results/b4.txt
