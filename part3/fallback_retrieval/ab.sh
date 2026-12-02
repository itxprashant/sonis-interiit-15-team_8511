#!/bin/bash
# resources: 16 CPUs, 1 GPU, 128G RAM
# time limit: 01:30:00
# Fallback retrieval A/B on the clean validation split (fallback_retrieval/README.md). One A100. submit from the synced repo
# root (cluster.env there):
#   smoke: submit -q debug -l walltime=00:30:00 -v SMOKE=1 fallback_retrieval/ab.sh
#   full:  submit -v TAG=v1 fallback_retrieval/ab.sh
# Arms (same tagger labels and transliteration, copied from the first): shipped (frontend.fallback as is); langgen (langgen bank
# only, fuzzy + multilingual-e5-small: what a new language gets); merged (our golden bank + langgen, fuzzy + e5: the hi / ta
# proposal); merged_fuzzy (the same, fuzzy only). Each: run spans e2e, score plain (rows_strict/) and REVIEWED=1 (rows/), then
# fallback_retrieval.compare -> $ROOT/report/REPORT.md, diff.tsv. Outputs: $W/fbret_out/$TAG (smoke: ${TAG}_smoke).
# Model defaults as eval/jobs/holy.sh had them when the A/B ran; FB_RET_E5 (default $W/models/multilingual-e5-small) is the only new model.
set -o pipefail
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
RIME=${RIME:-$CLUSTER_ROOT}; cd "$RIME"
export TAGGER_DIR=${TAGGER_DIR:-$W/final_v7/runs/tagger_lora_large_r64/ckpt_adapter.pt}
export ENCODER=${ENCODER:-$MURIL_DIR} MLM=${MLM:-$MURIL_DIR} SENSE_LORA=${SENSE_LORA:-$W/models/sense_lora_large_a} SENSE_PAIR=${SENSE_PAIR:-$W/short_sense_pair/weights}
export FB_LLM=${FB_LLM:-$M/gemma-4-e4b-it} XLIT_DIR=${XLIT_DIR:-$XLIT_MODEL_DIR}
E5=${FB_RET_E5:-$W/models/multilingual-e5-small}
TAG=${TAG:-v1}
if [ "${SMOKE:-0}" = "1" ]; then export N_ITEMS=${N_ITEMS:-3}; TAG=${TAG}_smoke; fi
export SET=${SET:-clean} SPLIT=${SPLIT:-validation}
ROOT=${OUT_ROOT:-$W/fbret_out/$TAG}; SHIP=$ROOT/shipped; LG=$ROOT/langgen; MG=$ROOT/merged; MF=$ROOT/merged_fuzzy   # not A/B/C: cache_env sets C
cache_env inductor triton xdg tmp hf; mkdir -p $SHIP $LG $MG $MF $W/logs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$RIME OMP_NUM_THREADS=8
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "sha $(cat .synced_sha 2>/dev/null) ROOT=$ROOT SET=$SET SPLIT=$SPLIT N_ITEMS=${N_ITEMS:-all} TAGGER_DIR=$TAGGER_DIR FB_LLM=$FB_LLM E5=$E5"

# preflight: fail before any GPU work
"$TORCH_PY" -c "import torch, transformers, xgrammar, pandas, rapidfuzz, peft; from frontend.common.reading import namespace; namespace(); import fallback_retrieval.proposer" \
  || { echo "!!!! preflight: $TORCH_PY cannot import the stack"; exit 1; }
"$TORCH_PY" -c "import triton" 2>/dev/null && echo "triton ok (fast E4B engine)" || echo "no triton: the HF decode path (slower, same readings)"
if [ "${FAKE:-0}" != "1" ]; then                                                 # FAKE=1: no models (a CPU dry run of this script)
  { test -f "$TAGGER_DIR" || test -f "$TAGGER_DIR/model.pt"; } || { echo "!!!! no tagger at $TAGGER_DIR"; exit 1; }
  test -f "$FB_LLM/config.json" || { echo "!!!! no Gemma 4 E4B at $FB_LLM"; exit 1; }
  test -f "$E5/config.json" || { echo "!!!! no multilingual-e5-small at $E5"; exit 1; }
  if [ "${RIME_SENSE:-lora}" = lora ]; then test -d "$SENSE_LORA" || { echo "!!!! no short-form scorers at $SENSE_LORA (RIME_SENSE=lora)"; exit 1; }; fi
fi
test -s fallback_retrieval/data/bank_hi.jsonl && test -s fallback_retrieval/data/bank_ta.jsonl && test -s fallback_retrieval/data/golden_hi.jsonl && test -s fallback_retrieval/data/golden_ta.jsonl || { echo "!!!! no bank files"; exit 1; }
echo "preflight ok"

FAILED=()
bench() {                                   # bench <out dir> <module> <stage args...>
  local out=$1 mod=$2; shift 2; echo "==== [$(basename $out)] $mod $* $(date +%T)"
  OUT_DIR=$out "$TORCH_PY" -u -m $mod "$@" 2>&1 | tee -a "$out/log.txt" | grep -vE "Loading weights|it/s\]" | tail -5
  local rc=${PIPESTATUS[0]}; [ $rc = 0 ] || { echo "!!!! $mod $* failed in $out"; FAILED+=("$(basename $out) $*"); }
  return $rc
}
score() {                                   # plain scorer -> rows_strict/, REVIEWED=1 -> rows/
  local out=$1
  REVIEWED=0 bench $out eval.runner.bench score && rm -rf $out/rows_strict && mv $out/rows $out/rows_strict && cp $out/REPORT.md $out/REPORT_strict.md
  REVIEWED=1 bench $out eval.runner.bench score
}

bench $SHIP eval.runner.bench items || exit 1
bench $SHIP eval.runner.bench tag || exit 1
bench $SHIP eval.runner.bench xlit e2e || exit 1
for X in $LG $MG $MF; do cp $SHIP/items.json $SHIP/labels_tagger.json $SHIP/labels_decode.json $SHIP/xlit_e2e.json $X/; done

bench $SHIP eval.runner.bench run spans e2e                                          # shipped reader
FB_RET_SOURCES=langgen FB_RET_E5=$E5 bench $LG fallback_retrieval.bench run spans e2e          # langgen bank only
FB_RET_SOURCES=golden,langgen FB_RET_E5=$E5 bench $MG fallback_retrieval.bench run spans e2e   # ours + langgen
FB_RET_SOURCES=golden,langgen FB_RET_E5= bench $MF fallback_retrieval.bench run spans e2e      # ours + langgen, fuzzy only
for X in $SHIP $LG $MG $MF; do score $X; done

"$TORCH_PY" -m fallback_retrieval.compare $SHIP $LG $MG $MF --names shipped,langgen,merged,merged_fuzzy --out $ROOT/report || FAILED+=(compare)
echo "failed: ${FAILED[*]:-none}"; date
