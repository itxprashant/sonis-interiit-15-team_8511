#!/bin/bash
# L = the final Tamil scorer (MMS-1b-all letters, worst-10% GOP), unchanged, on E1 + E2.
cd "$(dirname "$0")"
../pronunciation_scorer/.venv/bin/python ../pronunciation_scorer/pron_scorer.py \
  --input_manifest data/manifest_e1e2.csv --output_scores results/letters_e1e2.csv --device mps
echo LETTERS_DONE
