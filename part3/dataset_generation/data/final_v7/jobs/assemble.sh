#!/bin/bash
# resources: 8 CPUs, 1 GPU, 48G RAM
# time limit: 00:45:00
# Retrain data for docs/plans/endterm_tagger_renderer_fixes.md (CPU work; the queue wants a GPU slot):
#   1. name_merge: train_v7 / v5dev / synth_dev + NAME pass answers ($W/final_v7/names) -> data_fix/<set>.jsonl (NAME = any proper noun)
#   2. swaps.py on data_fix/train_v7.jsonl -> data_fix/swaps/*.jsonl (count, id_contrast, mixed_fraction, dot_clock, decimal_contrast)
#   3. name_swaps.py on the rows the NAME pass left unchanged (their NAME spans are persons) -> data_fix/name_swaps/name_swaps.jsonl
# Gazetteer TSVs: $W/final_v7/gazetteer (rsync outputs/gazetteer there). submit from the repo root:
#   submit -v RIME=$W/rime_fix dataset_generation/data/final_v7/jobs/assemble.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing"; exit 1; }
D=$W/final_v7/data; N=${NAMES:-$W/final_v7/names}; O=${OUT:-$W/final_v7/data_fix}; G=${GAZ:-$W/final_v7/gazetteer}
RIME=${RIME:-$W/rime_fix}; cd "$RIME" || exit 1
PY=${PY:-$TORCH_PY}; export PYTHONPATH=$RIME PYTHONUNBUFFERED=1
mkdir -p $O/swaps $O/name_swaps
date; echo "sha $(cat .synced_sha 2>/dev/null) names=$N out=$O"
for SET in train_v7 v5dev synth_dev; do
  echo "==== merge $SET $(date +%T)"
  $PY -m dataset_generation.data.final_v7.name_merge $D/$SET.jsonl $N $SET $O/$SET.jsonl --disputed ${DISPUTED:-keep} || { echo "!!!! merge $SET FAILED"; exit 1; }
done
echo "==== swaps $(date +%T)"
$PY -m dataset_generation.data.final_v7.swaps $O/train_v7.jsonl $O/swaps --heldout tagger/tests/regress/heldout_vocab.json || echo "!!!! swaps FAILED"
echo "==== name swaps $(date +%T)"
$PY - "$O/train_v7.jsonl" "$O/train_v7.persons.jsonl" <<'EOF'
import json, sys
n = 0
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for line in open(sys.argv[1], encoding="utf-8"):
        if '"name_merge"' not in line: f.write(line); n += 1
print(f"rows the NAME pass left unchanged: {n}")
EOF
$PY -m dataset_generation.data.final_v7.name_swaps $O/train_v7.persons.jsonl $G $O/name_swaps --heldout tagger/tests/regress/heldout_vocab.json \
  || echo "!!!! name swaps FAILED"
rm -f $O/train_v7.persons.jsonl
wc -l $O/*.jsonl $O/swaps/*.jsonl $O/name_swaps/*.jsonl; date
