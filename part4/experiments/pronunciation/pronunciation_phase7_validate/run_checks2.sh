#!/bin/sh
# Extra checks on the real PART_FOUR_DATASET (restored 28 Nov ~14:15); starts after run_checks.sh
export HF_HUB_OFFLINE=1
H=$(cd "$(dirname "$0")" && pwd); cd "$H"
until grep -q "CHECKS DONE" results/checks.log 2>/dev/null; do sleep 20; done
P=$H/../TTSCOMP/pronunciation/.venv/bin/python
V=$H/../TTSCOMP/pronunciation/validation
M=$H/../PART_FOUR_DATASET/inputs/manifest.csv
L=results/checks.log
echo "== $(date '+%H:%M') A7b option C full run on PART_FOUR_DATASET" >> $L
(cd $H/../TTSCOMP && $P -m pronunciation.score --tamil_method optionc --input_manifest $M --output_scores $V/optionC_partfour_scores.csv \
   --details $V/optionC_partfour_details.csv --explanations $V/optionC_partfour_explanations.csv > $H/results/optionC_partfour.log 2>&1)
echo "A7b exit $?: $(tail -1 results/optionC_partfour.log)" >> $L
echo "== $(date '+%H:%M') A6b stress from PART_FOUR_DATASET" >> $L
rm -rf $V/stress_optionC
(cd $H/../TTSCOMP && $P -m pronunciation.tests.make_stress --source $H/../PART_FOUR_DATASET --out $V/stress_optionC > $H/results/stress2.log 2>&1 && \
 $P -m pronunciation.score --tamil_method optionc --input_manifest $V/stress_optionC/inputs/manifest.csv --output_scores $V/stress_optionC/scores.csv \
   --details $V/stress_optionC/details.csv >> $H/results/stress2.log 2>&1 && \
 $P -m pronunciation.tests.check_stress --dir $V/stress_optionC >> $H/results/stress2.log 2>&1)
echo "A6b exit $?: $(tail -2 results/stress2.log | tr '\n' ' ')" >> $L
echo "CHECKS2 DONE $(date '+%H:%M')" >> $L
