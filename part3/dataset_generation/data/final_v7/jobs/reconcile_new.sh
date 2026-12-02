#!/bin/bash
# resources: 8 CPUs, 1 GPU, 48G RAM
# time limit: 00:30:00
# Reconcile the endterm generated cells (data_new/gen.jsonl, labels_new/gen.{gemma,qwen}*.jsonl under prompt v7b) into
# data_fix/gen/ (docs/plans/endterm_tagger_renderer_fixes.md). Only the gen set: read / value are empty here, so the v7 data is
# never rewritten.   submit -v RIME=$W/rime_fix dataset_generation/data/final_v7/jobs/reconcile_new.sh
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing"; exit 1; }
RIME=${RIME:-$W/rime_fix}; cd "$RIME" || exit 1
PY=${PY:-$TORCH_PY}; export PYTHONPATH=$RIME PYTHONUNBUFFERED=1
E=$W/final_v7/empty_sets; O=${OUT:-$W/final_v7/data_fix/gen}
LAB=$W/final_v7/labels_new; GEN=$W/final_v7/data_new/gen.jsonl
if [ "${SFX:-}" = "c2" ]; then LAB=$W/final_v7/labels_c2; GEN=$W/final_v7/data_c2in/gen.jsonl; O=${OUT:-$W/final_v7/data_c2/gen}; fi
case "${SFX:-}" in c2|"") ;; *) LAB=$W/final_v7/labels_$SFX; GEN=$W/final_v7/data_${SFX}in/gen.jsonl; O=${OUT:-$W/final_v7/data_$SFX/gen} ;; esac   # c3, c3b ...
mkdir -p $E $O; : > $E/read.jsonl; : > $E/value.jsonl
date; echo "sha $(cat .synced_sha 2>/dev/null)"
$PY -m dataset_generation.data.final_v7.reconcile --sets $E --labels $LAB --gen $GEN --out $O \
  || { echo "!!!! reconcile FAILED"; exit 1; }
if [ -n "${SFX:-}" ]; then $PY -m dataset_generation.data.final_v7.gates --data $O || echo "!!!! gates FAILED"; fi
# SALVAGE=1: salvage.py --gemma-wins over the rows reconcile dropped -> $O/../salvage/ (C3; C2's salvage was run by hand on 30 Nov)
if [ "${SALVAGE:-0}" = 1 ]; then $PY -m dataset_generation.data.final_v7.salvage --gen $GEN --labels $LAB --dropped $O/dropped.jsonl --out $O/../salvage --gemma-wins \
  || echo "!!!! salvage FAILED"; wc -l $O/../salvage/*.jsonl; fi
wc -l $O/*.jsonl; date
