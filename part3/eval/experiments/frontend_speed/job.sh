#!/bin/bash
# resources: 16 CPUs, 1 GPU, 128G RAM
# time limit: 06:00:00
# Before / after latency of the frontend (eval/experiments/frontend_speed/README.md). submit from the synced *after* tree's root:
#   submit -v RUN_TAG=run1,BEFORE=$W/speed/before/rime eval/experiments/frontend_speed/job.sh
#   smoke: submit -q debug -l walltime=00:30:00 -v RUN_TAG=smoke,LIMIT=100 eval/experiments/frontend_speed/job.sh
#   A/A (noise floor): -v RUN_TAG=aa,AFTER=$W/speed/before/rime (the harness runs from the submit tree; each worker imports its own tree)
#   SENSE_CHECK=0 skips the GPU check of the short-form scores (sense_check.py; always the submit tree's code); SENSE_LIMIT=N caps it.
#   TAG_CHECK=0 skips the GPU check of the batched tagger heads (tag_check.py, at bs 64 and bs 1); TAG_LIMIT=N caps it (bs 1: TAG_LIMIT1).
#   REUSE=1 keeps $OUT/rows.jsonl of a run whose batch step failed (no single calls again; the log is appended to).
# Outputs: $W/speed/$RUN_TAG/{rows.jsonl,meta.json,batch.json,summary.json,summary.md,sense_check.json,tag_check_bs{64,1}.json}. Site values: cluster.env.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
AFTER=${AFTER:-$CLUSTER_ROOT}; BEFORE=${BEFORE:-$W/speed/before/rime}; cd "$CLUSTER_ROOT"
export TAGGER_DIR=${TAGGER_DIR:-$W/final_v7/runs/C3/ckpt_8000.pt}              # the shipped tagger (docs/components/tagger.md)
export ENCODER=${ENCODER:-$MURIL_DIR} MLM=${MLM:-$MURIL_DIR}
export FB_LLM=${FB_LLM:-$M/gemma-4-e4b-it} XLIT_DIR=${XLIT_DIR:-$XLIT_MODEL_DIR}
OUT=${OUT:-$W/speed/${RUN_TAG:?set RUN_TAG}}
cache_env; mkdir -p $OUT $W/logs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$CLUSTER_ROOT OMP_NUM_THREADS=8 WORKER_THREADS=8
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "after $(cat $AFTER/.synced_sha 2>/dev/null) before $(cat $BEFORE/.synced_sha 2>/dev/null) OUT=$OUT LIMIT=${LIMIT:-0} BATCH=${BATCH:-64}"
test -f "$TAGGER_DIR" && test -f "$FB_LLM/config.json" && test -d "$BEFORE/frontend" || { echo "!!!! missing tagger, fallback model or before tree"; exit 1; }
EXTRA=()
for f in ${EXTRA_SETS:-$W/final_v7/data/synth_dev.jsonl $W/final_v7/data/v5dev.jsonl $W/final_v7/data/genfix.jsonl $W/final_v7/data/mine.jsonl}; do EXTRA+=(--extra "$f"); done
REUSE_ARGS=(); TEE=(tee); [ "${REUSE:-0}" = 1 ] && REUSE_ARGS=(--reuse-single) && TEE=(tee -a)
$TORCH_PY -u -m eval.experiments.frontend_speed.measure --tree before=$BEFORE --tree after=$AFTER --out $OUT "${EXTRA[@]}" \
  --limit ${LIMIT:-0} --batch ${BATCH:-64} "${REUSE_ARGS[@]}" 2>&1 | "${TEE[@]}" $OUT/log.txt || { echo "!!!! measure failed"; exit 1; }
$TORCH_PY -m eval.experiments.frontend_speed.compare $OUT | tee -a $OUT/log.txt
if [ "${SENSE_CHECK:-1}" = 1 ]; then
  $TORCH_PY -u -m eval.experiments.frontend_speed.sense_check --out $OUT "${EXTRA[@]}" --limit ${SENSE_LIMIT:-0} 2>&1 | tee $OUT/sense_check.log
fi
if [ "${TAG_CHECK:-1}" = 1 ]; then
  $TORCH_PY -u -m eval.experiments.frontend_speed.tag_check --out $OUT "${EXTRA[@]}" --limit ${TAG_LIMIT:-0} --bs 64 2>&1 | tee $OUT/tag_check.log
  $TORCH_PY -u -m eval.experiments.frontend_speed.tag_check --out $OUT "${EXTRA[@]}" --limit ${TAG_LIMIT1:-3000} --bs 1 2>&1 | tee -a $OUT/tag_check.log
fi
date
