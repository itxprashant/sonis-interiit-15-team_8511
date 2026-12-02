#!/bin/sh
# Phase 7 checks, sequential (one model process at a time). Log: results/checks.log
export HF_HUB_OFFLINE=1
H=$(cd "$(dirname "$0")" && pwd); cd "$H"
P=$H/../TTSCOMP/pronunciation/.venv/bin/python
V=$H/../TTSCOMP/pronunciation/validation
M=$H/../PART_4_DS_full/inputs/manifest.csv
L=results/checks.log
echo "== $(date '+%H:%M') A4 IndicConformer equivalence" >> $L
$P equiv_ic_p4.py >> results/equiv_ic.log 2>&1; echo "A4 exit $?: $(tail -1 results/equiv_ic.log)" >> $L
echo "== $(date '+%H:%M') A5 regression (earlier settings)" >> $L
(cd $H/../TTSCOMP && $P -m pronunciation.score --tamil_method optionc --input_manifest $M --output_scores $H/results/old_settings_scores.csv \
   --details $H/results/old_settings_details.csv --hindi-model phoneme --aggregate worst10 > $H/results/old_settings.log 2>&1)
$P regress_vs_stored.py results/old_settings_details.csv >> $L 2>&1; echo "A5 exit $?" >> $L
echo "== $(date '+%H:%M') A7 option C full run on PART_4_DS_full" >> $L
(cd $H/../TTSCOMP && $P -m pronunciation.score --tamil_method optionc --input_manifest $M --output_scores $V/optionC_part4full_scores.csv \
   --details $V/optionC_part4full_details.csv --explanations $V/optionC_part4full_explanations.csv > $H/results/optionC.log 2>&1)
echo "A7 exit $?: $(tail -1 results/optionC.log)" >> $L
echo "== $(date '+%H:%M') A6 stress" >> $L
(cd $H/../TTSCOMP && $P -m pronunciation.tests.make_stress --source $H/../PART_4_DS_full --out $H/results/stress > $H/results/stress.log 2>&1 && \
 $P -m pronunciation.score --tamil_method optionc --input_manifest $H/results/stress/inputs/manifest.csv --output_scores $H/results/stress/scores.csv \
   --details $H/results/stress/details.csv >> $H/results/stress.log 2>&1 && \
 $P -m pronunciation.tests.check_stress --dir $H/results/stress >> $H/results/stress.log 2>&1)
echo "A6 exit $?: $(tail -2 results/stress.log | tr '\n' ' ')" >> $L
echo "CHECKS DONE $(date '+%H:%M')" >> $L
