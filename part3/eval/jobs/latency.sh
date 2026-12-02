#!/bin/bash
# resources: 16 CPUs, 1 GPU, 128G RAM
# time limit: 01:00:00
# Single-reply latency (eval/experiments/latency/README.md): the final frontend per stage, the Appendix C baseline streamed, the TTS paths, on one A100.
# Runs the code it was submit'd from. Outputs: $W/latency/$TAG/latency_<mode>.json. MODES: modes joined by '+' (default ours+sarvam+tts).
# RUN=<a finished bench run folder> adds same_as_scored (ours, sarvam) and the render traces the bridge reads (tts).
# Site values (W, M, TORCH_PY, VLLM_ENV, MURIL_DIR, XLIT_MODEL_DIR) come from cluster.env; submit from the repo root (docs/cluster/cluster.md).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
RIME=${RIME:-$CLUSTER_ROOT}; cd "$RIME"                                           # the code submit was run from (RIME= another synced copy)
export TAGGER_DIR=${TAGGER_DIR:-$RIME/weights/tagger_lora_large/tagger_lora_large.pt}   # the shipped tagger: a LoRA adapter on MuRIL-large (fetch_large_files.py restores it; eval/release/weights.md); V2_s1234 must not ship (PS §9)
export ENCODER=${ENCODER:-$RIME/weights/muril-large-cased} MLM=${MLM:-$MURIL_DIR} SENSE_LORA=${SENSE_LORA:-$RIME/weights/sense_lora_large_2}   # the shared MuRIL-large (shipped, weights/muril-large-cased: the tagger adapter and L12 sit on it); MLM: MuRIL-base (spelling rerank); the short-form reader, two LoRA adapters on MuRIL-large (RIME_SENSE=lora); RIME_SENSE=pair (a research option, weights not shipped) reads SENSE_PAIR: set it yourself
export RIME_XLIT=${RIME_XLIT:-freq} RIME_XLIT_FALLBACK=${RIME_XLIT_FALLBACK:-on} RIME_FB_RETRIEVAL=${RIME_FB_RETRIEVAL:-fuzzy}   # the shipped pipeline: the frequency spelling ranker, its E4B word fallback, fallback retrieval
export SPELL_FREQ=${SPELL_FREQ:-$RIME/weights/spell_freq} RIME_SHARED_ENCODER=${RIME_SHARED_ENCODER:-$ENCODER}   # the ranker's weights; one MuRIL-large copy for the tagger, the ranker and the reader
export FB_LLM=${FB_LLM:-$M/gemma-4-e4b-it}                                     # the parse-only fallback (on by default; RIME_FALLBACK=off = the ablation)
export XLIT_DIR=${XLIT_DIR:-$XLIT_MODEL_DIR} REF_DIR=${REF_DIR:-$RIME/eval/runner/ref_voices}
export OMNIVOICE=${OMNIVOICE:-$M/omnivoice}
for v in VOICE_DIR; do [ -n "${!v:-}" ] && export $v; done                       # optional, passed through when set (VARS="VOICE_DIR=...")
SARVAM=${SARVAM:-$M/sarvam-m}
export SARVAM_REVISION=${SARVAM_REVISION:-$(head -1 "$SARVAM/.cache/huggingface/download/config.json.metadata" 2>/dev/null)}   # the snapshot hf downloaded (PS: 01534a53...), written to the baseline meta
TAG=${TAG:-v1}
MODES=${MODES:-ours+sarvam+tts}
export OUT=${OUT:-$W/latency/$TAG}
cache_env vllm inductor triton xdg tmp hf; mkdir -p $OUT $W/logs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$RIME OMP_NUM_THREADS=8
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
cuda_uuid_to_index                                                             # batch gives UUIDs; vLLM wants indices
date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "sha $(cat .synced_sha 2>/dev/null) OUT=$OUT MODES=$MODES RUN=${RUN:-none}"
for pc in "$TORCH_PY:torch,transformers,pandas,soundfile,rapidfuzz,omnivoice,peft,xgrammar"; do
  py=${pc%%:*}; mods=${pc#*:}                                                 # fail fast on a broken env, before any GPU hour
  $py -c "import $mods; from frontend.common.reading import namespace; namespace()" >/dev/null || { echo "!!!! preflight: $py cannot import $mods"; exit 1; }
done
case "+$MODES+" in *+sarvam+*) test -f "$SARVAM/config.json" || { echo "!!!! no sarvam-m at $SARVAM"; exit 1; } ;; esac
{ test -f "$TAGGER_DIR" || test -f "$TAGGER_DIR/model.pt"; } || { echo "!!!! no tagger at $TAGGER_DIR"; exit 1; }   # the shipped export or a final_v7 ckpt .pt; an m_ind run folder (research, not shipped)
[ "${RIME_FALLBACK:-on}" = off ] || test -f "$FB_LLM/config.json" || { echo "!!!! no fallback model at $FB_LLM (RIME_FALLBACK=off runs without it)"; exit 1; }
echo "preflight ok"

run() {                                                                        # run <mode>
  echo "==== $1 $(date +%T)"
  if ! $TORCH_PY -u -m eval.experiments.latency.measure "$1" --out "$OUT" ${RUN:+--run "$RUN"} 2>&1 | tee -a "$OUT/log_$1.txt"; then
    echo "!!!! mode $1 FAILED"; FAILED+=("$1")
  fi
}
serve_baseline() {                                                             # vLLM server on this node, flash_attn hidden
  PORT=$((18700 + RANDOM % 500))
  TOK=$C/sarvam_tok; mkdir -p $TOK; cp "$SARVAM"/{tokenizer.json,special_tokens_map.json,config.json,generation_config.json} $TOK/    # read as LlamaTokenizer, sarvam-m gets no Indic text and no spaces (RUNBOOK)
  "$TORCH_PY" -c "import json,sys; c=json.load(open(sys.argv[1])); c['tokenizer_class']='PreTrainedTokenizerFast'; json.dump(c,open(sys.argv[2],'w'),ensure_ascii=False)" "$SARVAM/tokenizer_config.json" $TOK/tokenizer_config.json
  PATH="$VLLM_ENV/bin:$PATH" "$VLLM_ENV/bin/python" shared/jobs/serve_vllm.py serve "$SARVAM" --tokenizer $TOK --host 127.0.0.1 --port $PORT \
    --served-model-name sarvam-m --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 8192 --max-num-seqs 64 \
    --trust-remote-code > "$OUT/vllm_baseline.log" 2>&1 &
  SPID=$!
  vllm_wait $PORT 90 || { echo "!!!! vLLM did not start"; tail -40 "$OUT/vllm_baseline.log"; kill $SPID; return 1; }
  "$TORCH_PY" eval/jobs/check_tokenizer.py http://127.0.0.1:$PORT || { echo "!!!! the server loses text: see RUNBOOK"; kill $SPID; return 1; }
  export LLM_URL=http://127.0.0.1:$PORT/v1; echo "baseline server up $(date +%T)"
}

# ours and tts first, one model at a time on the GPU; the vLLM server (0.90 of the card) is up only while sarvam runs.
FAILED=()
for m in ${MODES//+/ }; do
  case $m in
    sarvam) if serve_baseline; then run sarvam; kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; else FAILED+=(sarvam); fi ;;
    ours|tts) run $m ;;
    *) echo "!!!! unknown mode $m (ours, sarvam, tts)"; FAILED+=($m) ;;
  esac
done
echo "failed modes: ${FAILED[*]:-none}"; date
