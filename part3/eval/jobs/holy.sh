#!/bin/bash
# resources: 16 CPUs, 1 GPU, 128G RAM
# time limit: 06:00:00
# The holy bench, every stage on one A100 (load a model, run it, free it). Runs the code it was submit'd from (jobs/run.sh syncs it).
# Outputs: $W/holy_out/$TAG (outside the synced tree). Finished stages resume (TTS / ASR / LLM skip work already done).
#   smoke:  jobs/run.sh smoke        (debug queue, N_ITEMS=1 per pair x slice, STRICT=1)
#   full:   jobs/run.sh full         (standard queue, the whole test split)
# STAGES: bench stages joined by '+', arguments by ':' (batch splits -v on commas). Default: everything. See ../RUNBOOK.md.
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
export OMNIVOICE=${OMNIVOICE:-$M/omnivoice} INDIC_CORE=${INDIC_CORE:-$M/indic-transcribe-core} INDIC_FLEX=${INDIC_FLEX:-$M/indic-transcribe-flex}
export WHISPER=${WHISPER:-$M/faster-whisper-large-v3}
export WHISPER_V3=${WHISPER_V3:-$M/whisper-large-v3} WAVLM_SV=${WAVLM_SV:-$M/wavlm-base-plus-sv}                  # the PS tools: CER (asr:whisper_v3) and speaker similarity (sv)
for v in VOICE_DIR VOICE_ENROLL CI_SEED TTS_VOICE P2_SYSTEM; do [ -n "${!v:-}" ] && export $v; done            # optional, passed through when set (VARS="VOICE_DIR=...")
export P2C P2_PY P2_W                                                          # Part 2's development folder, read only, not shipped: TTS_VOICE=part2 (eval/jobs/part2_voice.sh) and part2_frozen's dev-enrollee speakers (unset: the shipped reference voices)
export P2_REPO=${P2_REPO:-$RIME/../part2}                                         # TTS_VOICE=part2_frozen (the default voice): Part 2's submitted folder (its run_inference.sh)
for v in P2_ENV_SETUP P2_PYTHON P2_DENOISE_PYTHON P2_SEEDVC_PYTHON P2_MODELS_DIR P2_LARGE_DIR P2_SEEDVC_CODE P2_WORK_DIR P2_SEED; do [ -n "${!v:-}" ] && export $v; done
SARVAM=${SARVAM:-$M/sarvam-m}
export SARVAM_REVISION=${SARVAM_REVISION:-$(head -1 "$SARVAM/.cache/huggingface/download/config.json.metadata" 2>/dev/null)}   # the snapshot hf downloaded (PS: 01534a53...), written to the baseline meta
TAG=${TAG:-v1}
if [ "${SMOKE:-0}" = "1" ]; then export N_ITEMS=${N_ITEMS:-1} STRICT=1; TAG=${TAG}_smoke; fi
export SET=${SET:-clean} SPLIT=${SPLIT:-test} OUT_DIR=${OUT_DIR:-$W/holy_out/$TAG}
cache_env vllm inductor triton xdg tmp hf; mkdir -p $OUT_DIR $W/logs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$RIME OMP_NUM_THREADS=8
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
cuda_uuid_to_index                                                             # batch gives UUIDs; vLLM wants indices
date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "sha $(cat .synced_sha 2>/dev/null) OUT_DIR=$OUT_DIR SET=$SET SPLIT=$SPLIT N_ITEMS=${N_ITEMS:-all}"
for pc in "$TORCH_PY:torch,transformers,pandas,soundfile,rapidfuzz,omnivoice,peft,xgrammar"; do
  py=${pc%%:*}; mods=${pc#*:}                                                 # fail fast on a broken env, before any GPU hour
  $py -c "import $mods; from frontend.common.reading import namespace; namespace()" >/dev/null || { echo "!!!! preflight: $py cannot import $mods"; exit 1; }
done
test -f "$SARVAM/config.json" || { echo "!!!! no sarvam-m at $SARVAM"; exit 1; }
{ test -f "$TAGGER_DIR" || test -f "$TAGGER_DIR/model.pt"; } || { echo "!!!! no tagger at $TAGGER_DIR"; exit 1; }   # the shipped export or a final_v7 ckpt .pt; an m_ind run folder (research, not shipped)
[ "${RIME_FALLBACK:-on}" = off ] || test -f "$FB_LLM/config.json" || { echo "!!!! no fallback model at $FB_LLM (RIME_FALLBACK=off runs without it)"; exit 1; }
if [[ "${STAGES:-tts}" == *tts* && "${TTS_VOICE:-part2_frozen}" == part2 ]]; then          # Part 2's development folder (not shipped)
  bash eval/jobs/part2_voice.sh --check || { echo "!!!! preflight: TTS_VOICE=part2 needs Part 2's development folder (P2C, P2_PY, P2_W; not shipped): its env cannot import the generation code"; exit 1; }
fi
if [[ "${STAGES:-tts}" == *tts* && "${TTS_VOICE:-part2_frozen}" == part2_frozen ]]; then   # the default voice, Part 2's submitted inference: its own checks on an empty batch
  test -f "$P2_REPO/scripts/run_inference.sh" || { echo "!!!! no Part 2 at $P2_REPO (set P2_REPO to the submitted part2/)"; exit 1; }
  if [ -n "${P2C:-}" ]; then test -d "$P2C" || { echo "!!!! P2C=$P2C is not a folder (unset it to speak in the shipped reference voices)"; exit 1; }
  else echo "note: P2C unset: the speakers are the shipped reference voices ($REF_DIR), not Part 2's dev enrollees (the reported heard numbers)"; fi
  mkdir -p "$OUT_DIR/part2_frozen"; printf 'enrollment,enroll_lang,text,lang,key,out\n' > "$OUT_DIR/part2_frozen/preflight.csv"
  P2_LD=$(printf %s "${LD_LIBRARY_PATH:-}" | tr : '\n' | { grep -v '12\.6' || true; } | paste -sd: -)
  LD_LIBRARY_PATH="$P2_LD" bash "$P2_REPO/scripts/run_inference.sh" --batch "$OUT_DIR/part2_frozen/preflight.csv" --out-dir "$OUT_DIR/part2_frozen" --system final \
    > "$OUT_DIR/part2_frozen/preflight.log" 2>&1 || { echo "!!!! preflight: Part 2's inference refused (see $OUT_DIR/part2_frozen/preflight.log)"; tail -20 "$OUT_DIR/part2_frozen/preflight.log"; exit 1; }
fi
echo "preflight ok"

run() {                                                                        # run <python> <bench stage and args>
  local py=$1; shift; echo "==== $* $(date +%T)"
  if ! $py -u -m eval.runner.bench "$@" 2>&1 | tee -a "$OUT_DIR/log_$(IFS=_; echo "$*").txt"; then
    echo "!!!! stage $* FAILED"; FAILED+=("$*"); [ "${STRICT:-0}" = "1" ] && exit 1
  fi
}
serve_baseline() {                                                             # vLLM server on this node, flash_attn hidden
  PORT=$((18700 + RANDOM % 500))
  TOK=$C/sarvam_tok; mkdir -p $TOK; cp "$SARVAM"/{tokenizer.json,special_tokens_map.json,config.json,generation_config.json} $TOK/    # read as LlamaTokenizer, sarvam-m gets no Indic text and no spaces (RUNBOOK)
  "$TORCH_PY" -c "import json,sys; c=json.load(open(sys.argv[1])); c['tokenizer_class']='PreTrainedTokenizerFast'; json.dump(c,open(sys.argv[2],'w'),ensure_ascii=False)" "$SARVAM/tokenizer_config.json" $TOK/tokenizer_config.json
  PATH="$VLLM_ENV/bin:$PATH" "$VLLM_ENV/bin/python" shared/jobs/serve_vllm.py serve "$SARVAM" --tokenizer $TOK --host 127.0.0.1 --port $PORT \
    --served-model-name sarvam-m --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 8192 --max-num-seqs 64 \
    --trust-remote-code > "$OUT_DIR/vllm_baseline.log" 2>&1 &
  SPID=$!
  vllm_wait $PORT 90 || { echo "!!!! vLLM did not start"; tail -40 "$OUT_DIR/vllm_baseline.log"; kill $SPID; return 1; }
  "$TORCH_PY" eval/jobs/check_tokenizer.py http://127.0.0.1:$PORT || { echo "!!!! the server loses text: see RUNBOOK"; kill $SPID; return 1; }
  export LLM_URL=http://127.0.0.1:$PORT/v1; echo "baseline server up $(date +%T)"
}

FAILED=()
STAGES=${STAGES:-items+tag+xlit:decode+xlit:e2e+run:spans:decode+run:spans:e2e+tag:rules+xlit:e2e:rules+run:rules:e2e+run:baseline:e2e+run:baseline_clean:e2e+tts+asr:core+asr:flex+asr:whisper_v3+sv+score}
for st in ${STAGES//+/ }; do
  args=${st//:/ }
  case $st in
    run:baseline_clean*) run $TORCH_PY $args ;;                     # reads the completions run:baseline cached: no server
    run:baseline*) if [ "${LLM_CACHED:-0}" = "1" ]; then run $TORCH_PY $args   # every completion cached: no server
                   elif serve_baseline; then run $TORCH_PY $args; kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; else FAILED+=(baseline); fi
                   "$TORCH_PY" eval/jobs/check_baseline.py "$OUT_DIR" || { echo "!!!! baseline replies look damaged: stopping before TTS"; exit 1; } ;;
    *) run $TORCH_PY $args ;;
  esac
done
echo "failed stages: ${FAILED[*]:-none}"; date
