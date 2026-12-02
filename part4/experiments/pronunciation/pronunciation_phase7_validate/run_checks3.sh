#!/bin/sh
# Re-run A7 and A6 (they failed at 14:16-14:22 because PART_4_DS_full vanished from the RIME root); after run_checks2
export HF_HUB_OFFLINE=1
H=$(cd "$(dirname "$0")" && pwd); cd "$H"
until grep -q "CHECKS2 DONE" results/checks.log 2>/dev/null; do sleep 20; done
P=$H/../TTSCOMP/pronunciation/.venv/bin/python
V=$H/../TTSCOMP/pronunciation/validation
M=$H/../PART_4_DS_full/inputs/manifest.csv
L=results/checks.log
echo "== $(date '+%H:%M') A7 (re-run) option C full run on PART_4_DS_full" >> $L
(cd $H/../TTSCOMP && $P -m pronunciation.score --tamil_method optionc --input_manifest $M --output_scores $V/optionC_part4full_scores.csv \
   --details $V/optionC_part4full_details.csv --explanations $V/optionC_part4full_explanations.csv > $H/results/optionC.log 2>&1)
echo "A7 exit $?: $(tail -1 results/optionC.log)" >> $L
echo "== $(date '+%H:%M') A6 (re-run) stress from PART_4_DS_full" >> $L
rm -rf $H/results/stress
(cd $H/../TTSCOMP && $P -m pronunciation.tests.make_stress --source $H/../PART_4_DS_full --out $H/results/stress > $H/results/stress.log 2>&1 && \
 $P -m pronunciation.score --tamil_method optionc --input_manifest $H/results/stress/inputs/manifest.csv --output_scores $H/results/stress/scores.csv \
   --details $H/results/stress/details.csv >> $H/results/stress.log 2>&1 && \
 $P -m pronunciation.tests.check_stress --dir $H/results/stress >> $H/results/stress.log 2>&1)
echo "A6 exit $?: $(tail -2 results/stress.log | tr '\n' ' ')" >> $L
echo "CHECKS3 DONE $(date '+%H:%M')" >> $L
