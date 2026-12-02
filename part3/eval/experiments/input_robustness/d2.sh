#!/bin/bash
# resources: 16 CPUs, 1 GPU, 128G RAM
# time limit: 02:00:00
# Run D2 (README): D1's sets through the final system's spans@e2e, fallback on then off (same items, tags, transliteration),
# text only, then `fuzz score` per set. submit from the repo root.
#   SETS  '+'-joined fuzz sets (default devr_tune+dev+devr_hold+holdout3)
#   FBS   '+'-joined fallback settings (default on+off)
#   OUT   default $W/holy_out/d2_sanitizer (fb_<setting>/<set>/ under it); finished stages are not redone
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -eo pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
cd "$CLUSTER_ROOT"
export TAGGER_DIR=${TAGGER_DIR:-$W/final_v7/runs/B_s4/ckpt_30000.pt} FB_LLM=${FB_LLM:-$M/gemma-4-e4b-it}
SETS=${SETS:-devr_tune+dev+devr_hold+holdout3}; FBS=${FBS:-on+off}; OUT=${OUT:-$W/holy_out/d2_sanitizer}
cache_env inductor triton xdg tmp hf; mkdir -p "$OUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; echo "sha $(cat .synced_sha 2>/dev/null) SETS=$SETS FBS=$FBS OUT=$OUT"
test -f "$TAGGER_DIR" && test -f "$FB_LLM/config.json" || { echo "!!!! no tagger at $TAGGER_DIR or no fallback model at $FB_LLM"; exit 1; }
export RESEARCH_MANIFEST=$OUT/manifest.json                                   # job.py reads its model paths from a manifest
"$TORCH_PY" -c "import json,sys; json.dump(dict(models=dict(muril=sys.argv[1], xlit=sys.argv[2])), open(sys.argv[3], 'w'))" \
  "$MURIL_DIR" "$XLIT_MODEL_DIR" "$RESEARCH_MANIFEST"
IFS=+ read -ra SS <<< "$SETS"; IFS=+ read -ra FF <<< "$FBS"; FIRST=${FF[0]}
for fb in "${FF[@]}"; do
  O=$OUT/fb_$fb; echo "==== fallback $fb -> $O $(date +%T)"
  for s in "${SS[@]}"; do                                                     # the same items, tags and xlit as the first setting
    [ "$fb" = "$FIRST" ] || [ -e "$O/$s/items.json" ] || { mkdir -p "$O/$s"; cp "$OUT/fb_$FIRST/$s"/{items.json,labels_tagger.json,xlit_*.json} "$O/$s/"; }
  done
  RIME_FALLBACK=$fb "$TORCH_PY" -u -m eval.experiments.input_robustness.job text --sets "${SETS//+/,}" --systems spans --tagger "$TAGGER_DIR" --out "$O"
  for s in "${SS[@]}"; do
    "$TORCH_PY" -m eval.experiments.input_robustness.fuzz score --dir "$O/$s" --system spans > /dev/null
    "$TORCH_PY" -c "import json,sys; m=json.load(open(sys.argv[1])); print(sys.argv[2], 'errors', m.get('errors'), 'settings', m.get('settings'), 'fallback', m.get('fallback'))" "$O/$s/meta_spans@e2e.json" "$fb/$s"
  done
done
date
