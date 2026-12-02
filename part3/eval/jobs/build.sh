#!/bin/bash
# resources: 16 CPUs, 1 GPU
# time limit: 04:00:00
# Build the Part 3 eval set on one A100: serve Gemma 4 31B with vLLM on this node, then run every stage of eval.generator.run.
# Runs the code it was submit'd from (synced by shared/jobs/sync.sh). Outputs go to $W/eval_set_out (outside the synced
# tree, so a re-sync with --delete never touches them). Rerunning resumes: every Gemma call is cached there.
#
#   smoke (free):  submit -q debug -l walltime=00:30:00 -v LIMIT=2 eval/jobs/build.sh
#   full:          submit eval/jobs/build.sh
#   one stage:     submit -v STAGE=normalise eval/jobs/build.sh
#   balance slice: submit -v SET=balance,EVAL_SET_OUT=$W/eval_set_balance eval/jobs/build.sh   (BALANCE_PLAN.md)
#   extra slice:   submit -l walltime=01:30:00 -v SET=extra,EVAL_SET_OUT=$W/eval_set_extra eval/jobs/build.sh   (BALANCE_PLAN.md, "extra slice")
#   dev-R:         submit -v SET=devr,EVAL_SET_OUT=$W/devr_out,TAG_PROMPT=v5a,DEVR_DEDUPE=$W/tagger_v5/data/rows_synth.jsonl:$W/tagger_v5/data/rows_v1sub.jsonl eval/jobs/build.sh   (DEVR_PLAN.md)
#   RIME=<dir> runs the code synced to another folder (CLUSTER_RIME in shared/jobs/sync.sh)
# Site values (W, VLLM_ENV, GEMMA_SNAP, CONDA_SH, CONDA_MAIN_ENV, TRAIN_OUT) come from cluster.env; submit from the repo root (docs/cluster/cluster.md).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -eo pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
LIMIT=${LIMIT:-0}; STAGE=${STAGE:-all}; WORKERS=${WORKERS:-64}; SEQS=${SEQS:-128}; SET=${SET:-main}
export EVAL_SET_OUT=${EVAL_SET_OUT:-$W/eval_set_out}
export GEMMA_V1=${GEMMA_V1:-$TRAIN_OUT/out/train/gemma_v1.jsonl.gz}
export TAG_PROMPT=${TAG_PROMPT:-$TRAIN_OUT/tag/prompt.py}
RIME=${RIME:-$CLUSTER_ROOT}                                                       # the code submit was run from
[ "$TAG_PROMPT" = v5a ] && export TAG_PROMPT=$RIME/dataset_generation/data/tagging_v5/prompt.py   # eval-aligned prompt v5a, 16 tags
mkdir -p "$EVAL_SET_OUT" "$W/logs"
cd "$RIME"

source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
cuda_uuid_to_index                                                         # batch gives UUIDs; vLLM wants indices
date; hostname; nvidia-smi -L; echo "sha $(cat .synced_sha 2>/dev/null) limit=$LIMIT stage=$STAGE out=$EVAL_SET_OUT"
test -f "$GEMMA_SNAP/config.json" || { echo "FAIL: no Gemma snapshot at $GEMMA_SNAP"; exit 1; }

PORT=$((18700 + RANDOM % 500))
# the vLLM env's bin/ must be on PATH: torch inductor shells out to `ninja` during engine start-up
PATH="$VLLM_ENV/bin:$PATH" "$VLLM_ENV/bin/python" shared/jobs/serve_vllm.py serve "$GEMMA_SNAP" --host 127.0.0.1 --port $PORT \
  --served-model-name google/gemma-4-31B-it --dtype bfloat16 --tensor-parallel-size 1 --gpu-memory-utilization 0.92 \
  --max-model-len 16384 --max-num-seqs $SEQS --enable-prefix-caching --trust-remote-code \
  --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' > "$EVAL_SET_OUT/vllm.log" 2>&1 &
SPID=$!; trap "kill $SPID 2>/dev/null" EXIT
vllm_wait $PORT 120 || { echo "FAIL: vLLM did not start"; tail -40 "$EVAL_SET_OUT/vllm.log"; exit 1; }
echo "vLLM up $(date)"

# client: the repo's conda env (python 3.13, rapidfuzz for the parser flags); stdlib HTTP, no vllm import
set +u; source $CONDA_SH; conda activate $CONDA_MAIN_ENV
export PYTHONPATH=$RIME
python -m eval.generator.run $STAGE --set $SET --url http://127.0.0.1:$PORT/v1 --limit $LIMIT --workers $WORKERS 2>&1 | tee -a "$EVAL_SET_OUT/run.log"
date
