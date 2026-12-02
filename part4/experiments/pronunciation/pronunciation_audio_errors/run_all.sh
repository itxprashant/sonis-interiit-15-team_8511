#!/bin/sh
# Mispronounced-audio test. Log: run.log
set -e
export HF_HUB_OFFLINE=1
P=$(pwd)/.venv/bin/python
$P synth.py
$P score.py
$P evaluate.py
echo ALL DONE
