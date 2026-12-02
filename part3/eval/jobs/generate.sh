#!/bin/bash
# resources: 16 CPUs, 1 GPU, 128G RAM
# time limit: 03:00:00
# The end-term outputs (eval/runner/generate.py): the selected pooled replies in the pooled speaker's voice, ours and the baseline.
# One A100, two phases: (1) Sarvam-M served by vLLM writes the baseline completions into $OUT/baseline_completions.jsonl, then the
# server is stopped; (2) our frontend (tagger + fallback) writes ours' texts, then Part 2's frozen inference speaks both systems' texts
# (P2_REPO/scripts/run_inference.sh --batch --system final, in Part 2's own environments; eval/runner/part2_frozen.py).
# A rerun makes only the missing wavs (a finished wav is never overwritten) and asks the server only for missing completions.
# No error of ours stops the job: a missing or failing model of our frontend is only a WARN here (generate.py drops it and falls
# back, generate_meta.json "fallbacks"), and a baseline server that does not start or answer is a WARN too: ours is made all the
# same and only the baseline's missing wavs are flagged. Without Python, the speaker's enrollment or Part 2 nothing can be spoken:
# those stop the job before any work. Runs the code it was submit'd from.
# Arguments are env vars, passed with submit -v (batch splits -v on commas, so no commas in values):
#   INPUTS (the released folder, one folder per team: <released>/<team_id>/part3/...; or space-separated jsonl / CSV files),
#   SEED, EXCLUDE_TEAM, OUT   required. Each reply's pooled ID is team_id/item_id with the team from its folder (Appendix A).
#   PROMPT_DIR   required: the pooled speaker's enrollment, <lang>.wav for any of hi / ta / en (one clip serves both pairs;
#                Part 2 transcribes it and builds its anchor itself)
#   SYSTEM=ours|baseline|both (default both), SPEAKERS (file of pooled speaker ids), SPEAKER_ID (the pooled speaker whose
#   enrollment PROMPT_DIR holds: checked against the part3_speaker pick, `python -m eval.runner.generate --pick-speaker`),
#   CODE_COMMIT (the frozen commit, recorded in generate_meta.json from an unpacked code.zip), ID_KEY, TEXT_KEY, PAIR_KEY, TEAM_KEY, TEAM
#   P2_REPO (default: part2/ beside this repository) and Part 2's own variables (P2_PYTHON, P2_DENOISE_PYTHON, P2_SEEDVC_PYTHON,
#   P2_MODELS_DIR, P2_LARGE_DIR, P2_SEEDVC_CODE, P2_WORK_DIR; part2/README.md "Environments"), from cluster.env or submit -v; or
#   P2_ENV_SETUP, a file Part 2's scripts source first (part2/scripts/_common.sh) that activates its environments and sets those
#   CHECK_ONLY=1: only check $OUT (no models). FAKE=1: no models, a dry run with tones.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
RIME=${RIME:-$CLUSTER_ROOT}; cd "$RIME"                                           # the code submit was run from (RIME= another synced copy)
SARVAM=${SARVAM:-$M/sarvam-m}
export SARVAM_REVISION=${SARVAM_REVISION:-$(head -1 "$SARVAM/.cache/huggingface/download/config.json.metadata" 2>/dev/null)}   # the snapshot hf downloaded (PS: 01534a53...), written to the baseline meta
export TAGGER_DIR=${TAGGER_DIR:-$RIME/weights/tagger_lora_large/tagger_lora_large.pt}   # the shipped tagger: a LoRA adapter on MuRIL-large (fetch_large_files.py restores it; eval/release/weights.md)
export ENCODER=${ENCODER:-$RIME/weights/muril-large-cased} MLM=${MLM:-$MURIL_DIR} SENSE_LORA=${SENSE_LORA:-$RIME/weights/sense_lora_large_2}   # the shared MuRIL-large (shipped, weights/muril-large-cased: the tagger adapter and L12 sit on it); MLM: MuRIL-base (spelling rerank); the short-form reader, two LoRA adapters on MuRIL-large (RIME_SENSE=lora); RIME_SENSE=pair (a research option, weights not shipped) reads SENSE_PAIR: set it yourself
export RIME_XLIT=${RIME_XLIT:-freq} RIME_XLIT_FALLBACK=${RIME_XLIT_FALLBACK:-on} RIME_FB_RETRIEVAL=${RIME_FB_RETRIEVAL:-fuzzy}   # the shipped pipeline: the frequency spelling ranker, its E4B word fallback, fallback retrieval
export SPELL_FREQ=${SPELL_FREQ:-$RIME/weights/spell_freq} RIME_SHARED_ENCODER=${RIME_SHARED_ENCODER:-$ENCODER}   # the ranker's weights; one MuRIL-large copy for the tagger, the ranker and the reader
export XLIT_DIR=${XLIT_DIR:-$XLIT_MODEL_DIR} FB_LLM=${FB_LLM:-$M/gemma-4-e4b-it}
export P2_REPO=${P2_REPO:-$RIME/../part2}                                         # Part 2's submitted folder (its run_inference.sh)
for v in P2_ENV_SETUP P2_PYTHON P2_DENOISE_PYTHON P2_SEEDVC_PYTHON P2_MODELS_DIR P2_LARGE_DIR P2_SEEDVC_CODE P2_WORK_DIR P2_SEED; do [ -n "${!v:-}" ] && export $v; done
export P2_SEED=42                                                            # the frozen Part 2 item seed (part2/README.md "Seeds")
export LLM_MODEL=sarvam-m SYSTEM=${SYSTEM:-both}
OUT=${OUT:?set OUT}; mkdir -p "$OUT" $W/logs
cache_env vllm inductor triton xdg tmp hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$RIME OMP_NUM_THREADS=8
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
cuda_uuid_to_index                                                             # batch gives UUIDs; vLLM wants indices
date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "sha $(cat .synced_sha 2>/dev/null) OUT=$OUT SYSTEM=$SYSTEM SEED=${SEED:-} EXCLUDE_TEAM=${EXCLUDE_TEAM:-}"

if [ "${CHECK_ONLY:-0}" = "1" ]; then "$TORCH_PY" -m eval.runner.generate --out "$OUT" --check; exit $?; fi
: "${INPUTS:?set INPUTS}" "${SEED:?set SEED}" "${PROMPT_DIR:?set PROMPT_DIR}"
ARGS=(--inputs $INPUTS --seed "$SEED" --prompt-dir "$PROMPT_DIR" --out "$OUT" --system "$SYSTEM")
[ -n "${EXCLUDE_TEAM:-}" ] && ARGS+=(--exclude-team "$EXCLUDE_TEAM")
[ -n "${SPEAKERS:-}" ] && ARGS+=(--speakers "$SPEAKERS")
[ -n "${SPEAKER_ID:-}" ] && ARGS+=(--speaker-id "$SPEAKER_ID")
[ -n "${CODE_COMMIT:-}" ] && ARGS+=(--code-commit "$CODE_COMMIT")
for kv in ID_KEY:--id-key TEXT_KEY:--text-key PAIR_KEY:--pair-key TEAM_KEY:--team-key TEAM:--team; do n=${kv%%:*}; [ -n "${!n:-}" ] && ARGS+=("${kv#*:}" "${!n}"); done
if [ "${FAKE:-0}" != "1" ]; then
  "$TORCH_PY" -c "import torch, transformers, soundfile, peft; from frontend.common.reading import namespace; namespace()" >/dev/null || { echo "!!!! preflight: $TORCH_PY"; exit 1; }
  n=0; for l in hi ta en; do [ -f "$PROMPT_DIR/$l.wav" ] && n=$((n + 1)); done                     # at least one enrollment clip
  [ $n -gt 0 ] || { echo "!!!! no hi.wav / ta.wav / en.wav (the speaker's enrollment) in $PROMPT_DIR"; exit 1; }
  test -f "$P2_REPO/scripts/run_inference.sh" || { echo "!!!! no Part 2 at $P2_REPO (set P2_REPO to the submitted part2/)"; exit 1; }
  # Part 2's own checks (environments, public models, adapter, Seed-VC, donor bank) on a batch with no rows: nothing is generated
  mkdir -p "$OUT/part2"; printf 'enrollment,enroll_lang,text,lang,key,out\n' > "$OUT/part2/preflight.csv"
  P2_LD=$(printf %s "${LD_LIBRARY_PATH:-}" | tr : '\n' | { grep -v '12\.6' || true; } | paste -sd: -)     # as part2_frozen.run: not the vLLM CUDA
  LD_LIBRARY_PATH="$P2_LD" bash "$P2_REPO/scripts/run_inference.sh" --batch "$OUT/part2/preflight.csv" --out-dir "$OUT/part2" --system final > "$OUT/part2/preflight.log" 2>&1 \
    || { echo "!!!! preflight: Part 2's inference refused (see $OUT/part2/preflight.log)"; tail -20 "$OUT/part2/preflight.log"; exit 1; }
  # our models: a missing one is a warning, generate.py falls back without it (LOAD_STEPS) and records it
  # (a research switch, RIME_SENSE=pair / RIME_XLIT=head / a TAGGER_DIR run folder or ensemble, falls back to the shipped default)
  { test -f "$TAGGER_DIR" || test -f "$TAGGER_DIR/model.pt"; } || echo "WARN no tagger at $TAGGER_DIR: the shipped tagger (weights/tagger_lora_large), else the rules-only tagger reads"
  test -f "$FB_LLM/config.json" || echo "WARN no fallback model at $FB_LLM: the E4B fallback is dropped"
  case "$(printf %s "${RIME_SENSE:-lora}" | tr A-Z a-z)" in                     # the short-form reader's weights (frontend/planner/sense_pair.py)
    lora|on|1|true|yes) test -f "$SENSE_LORA/manifest.json" || echo "WARN no L12 weights at $SENSE_LORA: L12 is dropped" ;;
    pair) test -f "${SENSE_PAIR:-models/sense_pair}/manifest.json" || echo "WARN RIME_SENSE=pair: weights not shipped (SENSE_PAIR=${SENSE_PAIR:-unset}): the shipped short-form reader (weights/sense_lora_large_2) reads" ;;
  esac
  [ "$(printf %s "${RIME_XLIT:-}" | tr A-Z a-z)" = head ] && { test -f "${SPELL_HEAD:-models/spell_head}/head.pt" || echo "WARN RIME_XLIT=head: weights not shipped (SPELL_HEAD=${SPELL_HEAD:-unset}): RIME_XLIT=freq (weights/spell_freq) reads"; }
fi

baseline_phase() {                                                            # phase 1: the baseline completions (Appendix C request)
  test -f "$SARVAM/config.json" || { echo "WARN no sarvam-m at $SARVAM: no baseline completions"; return 1; }
  PORT=$((18700 + RANDOM % 500)); TOK=$W/cache/sarvam_tok; mkdir -p $TOK
  cp "$SARVAM"/{tokenizer.json,special_tokens_map.json,config.json,generation_config.json} $TOK/    # read as LlamaTokenizer, sarvam-m gets no Indic text and no spaces (RUNBOOK)
  "$TORCH_PY" -c "import json,sys; c=json.load(open(sys.argv[1])); c['tokenizer_class']='PreTrainedTokenizerFast'; json.dump(c,open(sys.argv[2],'w'),ensure_ascii=False)" "$SARVAM/tokenizer_config.json" $TOK/tokenizer_config.json
  PATH="$VLLM_ENV/bin:$PATH" "$VLLM_ENV/bin/python" shared/jobs/serve_vllm.py serve "$SARVAM" --tokenizer $TOK --host 127.0.0.1 --port $PORT \
    --served-model-name sarvam-m --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 8192 --max-num-seqs 64 \
    --trust-remote-code > "$OUT/vllm_baseline.log" 2>&1 &
  SPID=$!; trap "kill $SPID 2>/dev/null || true" EXIT
  local ok=0
  if ! vllm_wait $PORT 90 $SPID; then echo "WARN vLLM did not start: no baseline completions"; tail -40 "$OUT/vllm_baseline.log"; ok=1
  elif ! "$TORCH_PY" eval/jobs/check_tokenizer.py http://127.0.0.1:$PORT; then echo "WARN the server loses text (RUNBOOK): its completions are not used"; ok=1
  else
    echo "baseline server up $(date +%T)"
    LLM_URL=http://127.0.0.1:$PORT/v1 "$TORCH_PY" -u -m eval.runner.generate "${ARGS[@]}" --completions-only 2>&1 | tee -a "$OUT/log_generate.txt" \
      || { echo "WARN baseline completions stopped early: the cached ones are used"; ok=1; }
  fi
  kill $SPID 2>/dev/null; wait $SPID 2>/dev/null || true; unset LLM_URL                # free the GPU for the voice
  return $ok
}
if [ "$SYSTEM" != "ours" ] && [ "${FAKE:-0}" != "1" ]; then
  baseline_phase || echo "WARN baseline phase failed: ours is made anyway; baseline wavs without a completion are not made (flags)"
fi

echo "==== wavs $(date +%T)"                                                     # phase 2: ours' texts, then Part 2's voice for both systems
"$TORCH_PY" -u -m eval.runner.generate "${ARGS[@]}" 2>&1 | tee -a "$OUT/log_generate.txt"; rc=${PIPESTATUS[0]}
"$TORCH_PY" -m eval.runner.generate --out "$OUT" --check; chk=$?
echo "generate rc=$rc check rc=$chk"; date; exit $((rc || chk))
