#!/bin/bash
# resources: 8 CPUs, 1 GPU, 48G RAM
# time limit: 01:00:00
# C2 training data over the C1 set (docs/plans/endterm_tagger_renderer_fixes.md; CPU work, the queue wants a GPU slot). Reads $W/final_v7/data_fix
# (train_v7 / v5dev / synth_dev after the NAME merge) and writes $W/final_v7/data_c2/ (data_fix and data are NEVER written):
#   1. relabel_fix.py   data_fix/train_v7.jsonl -> data_c2/train_v7.jsonl (tab / aap / maa / abhi mislabels fixed) + relabel_fix.stats.md
#   2. swaps.py --families all   -> data_c2/swaps/*.jsonl (C1 families + unicode_fraction, superscript_unit, unit_variety, mixed_contrast) + stats.md
#   3. name_swaps.py --categories -> data_c2/name_swaps/name_swaps.jsonl (persons in rows the NAME pass left alone; places / orgs / brands / works in
#      the rows it changed, only where the gazetteer knows the span's category)
#   v5dev.jsonl and synth_dev.jsonl are copied unchanged. The generated cells are NOT here: reconcile_new.sh (SFX=c2) writes data_c2/gen.
# TRAIN list for the retrain: data_c2/train_v7.jsonl + data_c2/swaps/*.jsonl + data_c2/name_swaps/name_swaps.jsonl + data_c2/gen/train_v7.jsonl.
#   submit -v RIME=$W/rime_fix dataset_generation/data/final_v7/jobs/assemble_c2.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing"; exit 1; }
IN=${IN:-$W/final_v7/data_fix}; O=${OUT:-$W/final_v7/data_c2}; G=${GAZ:-$W/final_v7/gazetteer}
[ "$O" = "$W/final_v7/data_fix" ] || [ "$O" = "$W/final_v7/data" ] && { echo "!!!! refusing to write into $O"; exit 1; }
RIME=${RIME:-$W/rime_fix}; cd "$RIME" || exit 1
PY=${PY:-$TORCH_PY}; export PYTHONPATH=$RIME PYTHONUNBUFFERED=1
HELD=tagger/tests/regress/heldout_vocab.json
mkdir -p $O/swaps $O/name_swaps
date; echo "sha $(cat .synced_sha 2>/dev/null) in=$IN out=$O gazetteer=$G"
test -s $IN/train_v7.jsonl || { echo "!!!! no $IN/train_v7.jsonl (run assemble.sh first)"; exit 1; }
echo "==== relabel_fix $(date +%T)"
$PY -m dataset_generation.data.final_v7.relabel_fix $IN/train_v7.jsonl $O/train_v7.jsonl --stats $O/relabel_fix.stats.md || { echo "!!!! relabel_fix FAILED"; exit 1; }
for SET in v5dev synth_dev; do cp -f $IN/$SET.jsonl $O/$SET.jsonl; done
echo "==== swaps (all families) $(date +%T)"
$PY -m dataset_generation.data.final_v7.swaps $O/train_v7.jsonl $O/swaps --families all --heldout $HELD || echo "!!!! swaps FAILED"
echo "==== name swaps (persons + categories) $(date +%T)"
$PY -m dataset_generation.data.final_v7.name_swaps $O/train_v7.jsonl $G $O/name_swaps --categories --heldout $HELD || echo "!!!! name swaps FAILED"
wc -l $O/*.jsonl $O/swaps/*.jsonl $O/name_swaps/*.jsonl; date
