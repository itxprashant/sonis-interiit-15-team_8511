#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 01:00:00
# L3 pause tokens (README "L3 pause tokens", L3_DESIGN.md): a removable LoRA adapter + five tokens on the served OmniVoice.
# Code synced by pgoal_sync.sh to $W/prosody_goal/code; everything is written under $W/prosody_goal/l3, logs under $W/logs.
# Walltimes below are estimates (t1_omnivoice_lora measured 2.0 steps/s and 290x realtime token extraction on one A100; the
# study's runs took 17-21 s per clip with every stage): read the smoke's timing before sizing the real job.
#
#   removal     submit -q debug -l walltime=00:30:00 -N pgoal_l3_removal -v MODE=removal eval/experiments/prosody_goal/cluster_l3.sh
#               README rule 1 on 20 replies. No ADAPTER: a random non-zero adapter is put on and taken off (before any
#               training). With ADAPTER=<checkpoint folder>: that one; REQUIRED before pilot_eval / eval of it (L3-2 f).
#               Output removal/<run>_<checkpoint>_<manifest digest>/removal.json. Fails the job when the rule fails.
#   pilot_data  submit -l walltime=00:30:00 -N pgoal_l3_pdata -v MODE=pilot_data ...               the 5 h slice (SCALE=0.0833) -> data/pilot
#               (standard queue: it is real work, not a smoke; smoke: -q debug -v MODE=pilot_data,LIMIT=200,RUN=smoke)
#   pilot       submit -l walltime=00:30:00 -N pgoal_l3_pilot -v MODE=pilot ...                    500 steps on data/pilot -> runs/pilot
#               smoke first: submit -q debug -l walltime=00:20:00 -v MODE=pilot,STEPS=20,RUN=smoke ...
#   pilot_eval  submit -l walltime=00:45:00 -N pgoal_l3_peval -v MODE=pilot_eval ...               README rule 2 + L3-2 (c), both languages,
#               the Part 2 speaker (ADAPTER defaults to runs/pilot/checkpoint-500). Exits non-zero when the gate is not
#               passed or not measurable. smoke: -q debug -v MODE=pilot_eval,LIMIT=2,RUN=smoke (no gate on a LIMIT run)
#   data        submit -l walltime=01:30:00 -N pgoal_l3_data -v MODE=data ...                      the full set -> data/full
#   train       submit -l walltime=01:30:00 -N pgoal_l3_train -v MODE=train ...                    5000 steps -> runs/full
#               resume: -v MODE=train,RESUME=<checkpoint folder of the same run>. A run folder with checkpoints is
#               never written into without RESUME (use RUN=<new name>).
#   eval        submit -l walltime=04:30:00 -N pgoal_l3_eval -v MODE=eval,TAGS_DIR=<folder with tags_hi.jsonl, tags_ta.jsonl> ...
#               arms A / U / T on cases_<lang>_v20, one seed (REPS=1), every language of LANGS in turn (ADAPTER defaults
#               to runs/full/checkpoint-5000). Tags per language: TAGS_hi / TAGS_ta, else TAGS_DIR/tags_<lang>.jsonl;
#               TAGS=rule is the text-only stand-in for every language. Then, on the pulled run and its speaker.jsonl:
#               python -m eval.experiments.prosody_goal.l3_eval rule <run out> --speaker <speaker.jsonl>
# Variables (-v, comma-separated; lists use +): MODE, RUN, ADAPTER, LANGS (hi+ta), TAGS, TAGS_hi, TAGS_ta, TAGS_DIR, STEPS, SCALE,
#   LIMIT, REPS, VOICE_LIST, STAGES (tts+align+asr+f0), POLICY, MAX_HARD_SHARE, DENOISE_SHARE, QUOTAS (set=h+set=h), EMB_LR_MULT,
#   INIT, RESUME, MAX_MINUTES, PROMPT_TAGS, AGAIN (removal: test an adapter again).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -euo pipefail
W=${W:-/path/to/workdir/member_a}
R=/path/to/workdir                                    # read-only: shared models, data, environments
TTS=${TTS:-$R/models/omnivoice}; MMS=${MMS:-$R/models/mms-1b-all}; ASR=${ASR:-$R/models/indic-transcribe-core}
VOICES=${VOICES:-$W/member_c_part3_prosody/assets/voices}                     # the study's prompt audio (read only)
P_ALIGN=${P_ALIGN:-$W/prosody_goal/p_align}; L3=${L3:-$W/prosody_goal/l3}; CODE=${CODE:-$W/prosody_goal/code}
MODE=${MODE:-removal}; LANGS=${LANGS:-hi+ta}; LANGS=${LANGS//+/ }
BASE_SHA256=730839316de585f4c8298ec0e1712efc10fb19c6fa4e36eb741cb8d51ebcf6aa     # the served model.safetensors (audit_cluster.md A1)
mkdir -p "$W/logs" "$L3" "$W/cache/tmp"
LOG="$W/logs/pgoal_l3_${MODE}_${JOB_ID:-nojob}.log"
exec > >(tee -a "$LOG") 2>&1
SHA=$(cat "$CODE/.synced_sha" 2>/dev/null || echo unknown)
echo "mode=$MODE job=${JOB_ID:-} host=$(hostname) log=$LOG out=$L3 sha=$SHA $(date -Is)"
if [ -z "${JOB_ID:-}" ]; then echo "this script runs inside a batch job (submit), never on a login node"; exit 2; fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$CODE OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TMPDIR=$W/cache/tmp XDG_CACHE_HOME=$W/cache/xdg HF_HOME=$W/cache/hf
export TORCH_HOME=$W/cache/torch TORCHINDUCTOR_CACHE_DIR=$W/cache/torchinductor TRITON_CACHE_DIR=$W/cache/triton
export CUDA_CACHE_PATH=$W/cache/cuda NUMBA_CACHE_DIR=$W/cache/numba PYTHONPYCACHEPREFIX=$W/cache/pycache
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh

train_env() {      # t1_omnivoice_lora's own: conda `main` + its overlay (omnivoice 0.2.1, webdataset); peft 0.20 comes from `main`
  set +u                                                                       # conda's activate.d scripts read unset variables
  module load cuda/13.0
  source /path/to/anaconda3/etc/profile.d/conda.sh
  conda activate /path/to/anaconda3/envs/main
  source "$R/t1_omnivoice_lora/.venv-omni/bin/activate"
  set -u
  PY=python
  $PY -c "import torch, transformers, peft, omnivoice, webdataset, importlib.metadata as m; print('train env: torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'omnivoice', m.version('omnivoice'), 'cuda', torch.cuda.is_available())"
}
eval_env() {       # the study's generation environment, as its job.sh set it (same `main` underneath, so peft is there too)
  set +u
  module load cuda/12.6
  set -u
  PY=$R/member_b/envs/eval/bin/python
  export PATH="${PY%/*}:$PATH"
  $PY -c "import torch, transformers, peft, omnivoice, importlib.metadata as m; print('eval env: torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'omnivoice', m.version('omnivoice'), 'cuda', torch.cuda.is_available())"
}
gen_args() { echo --tts "$TTS" --aligner "$MMS" --asr "$ASR" --voices "$VOICES" --workspace "$W/prosody_goal" --git-sha "$SHA" --base-sha256 "$BASE_SHA256"; }

build_data() {                                                                 # $1 name, $2 scale
  local dest=$L3/data/$1 reserved=${RESERVED:-$P_ALIGN/manifest/reserved_speakers.json} quotas=()
  [ -f "$reserved" ] || { echo "no filled reserved_speakers.json at $reserved (run cluster_p_align.sh MODE=manifest first)"; exit 2; }
  [ -d "$P_ALIGN/labels" ] || { echo "no labels under $P_ALIGN/labels (Track P's alignment has not run)"; exit 2; }
  for q in ${QUOTAS//+/ }; do quotas+=(--quota "$q"); done
  $PY -m eval.experiments.prosody_goal.l3_data build --labels "$P_ALIGN/labels" --manifest "$P_ALIGN/manifest" --reserved "$reserved" \
    --out "$dest" --scale "$2" --policy "${POLICY:-fill}" --max-hard-share "${MAX_HARD_SHARE:-0.0}" --denoise-share "${DENOISE_SHARE:-0.5}" ${quotas[@]+"${quotas[@]}"}
  $PY -m eval.experiments.prosody_goal.l3_data pack --samples "$dest/samples.jsonl" --out "$dest/shards" --tts "$TTS" ${LIMIT:+--limit "$LIMIT"}
  head -c 1200 "$dest"/shards/labels_000.jsonl; echo; cat "$dest/shards/data.lst" | head -3
}
train() {                                                                      # $1 data name, $2 run name, $3 steps
  [ -s "$L3/data/$1/shards/data_config.json" ] || { echo "no shards under $L3/data/$1 (run MODE=pilot_data or MODE=data first)"; exit 2; }
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
  $PY -m eval.experiments.prosody_goal.l3_train --tts "$TTS" --data "$L3/data/$1/shards/data_config.json" --out "$L3/runs/$2" --steps "$3" \
    --emb-lr-mult "${EMB_LR_MULT:-10}" --init "${INIT:-punct}" --git-sha "$SHA" --base-sha256 "$BASE_SHA256" --check-init --save-every "${SAVE_EVERY:-1000}" \
    ${RESUME:+--resume "$RESUME"} ${MAX_MINUTES:+--max-minutes "$MAX_MINUTES"}
  tail -n 3 "$L3/runs/$2/train_log.jsonl"; cat "$L3/runs/$2/run_info.jsonl" | tail -n 1
}

QUOTAS=${QUOTAS:-}
case "$MODE" in
  removal)
    eval_env
    $PY -m eval.experiments.prosody_goal.l3_eval removal --out "$L3/removal" $(gen_args) ${ADAPTER:+--adapter "$ADAPTER"} ${LIMIT:+--n "$LIMIT"} ${AGAIN:+--again}
    ;;
  pilot_data) train_env; build_data "${RUN:-pilot}" "${SCALE:-0.0833}" ;;
  data)       train_env; build_data "${RUN:-full}" "${SCALE:-1.0}" ;;
  pilot)      train_env; train "${DATA:-pilot}" "${RUN:-pilot}" "${STEPS:-500}" ;;
  train)      train_env; train "${DATA:-full}" "${RUN:-full}" "${STEPS:-5000}" ;;
  pilot_eval)
    eval_env
    ADAPTER=${ADAPTER:-$L3/runs/pilot/checkpoint-${STEPS:-500}}
    failed=0
    for lang in $LANGS; do
      $PY -m eval.experiments.prosody_goal.l3_eval pilot --lang "$lang" --adapter "$ADAPTER" --removal-root "$L3/removal" \
        --out "$L3/eval/${RUN:-pilot}_$lang" $(gen_args) --stages "$(s=${STAGES:-tts+align}; echo "${s//+/,}")" \
        --prompt-tags "${PROMPT_TAGS:-aligned}" ${LIMIT:+--limit "$LIMIT"} ${VOICE_LIST:+--voice-list "${VOICE_LIST//+/,}"} || failed=1
      cat "$L3/eval/${RUN:-pilot}_$lang/token_effect.json" 2>/dev/null || true
    done
    if [ "$failed" != 0 ]; then echo "pilot gate not passed (or a language failed): L3 stops (README L3-2 c)"; exit 1; fi
    ;;
  eval)
    eval_env
    ADAPTER=${ADAPTER:-$L3/runs/full/checkpoint-${STEPS:-5000}}
    for lang in $LANGS; do                                                     # every language's tags must exist before any audio
      v=TAGS_$lang; tags=${!v:-${TAGS:-${TAGS_DIR:+$TAGS_DIR/tags_$lang.jsonl}}}
      [ -n "$tags" ] || { echo "no tags for $lang: TAGS_$lang=<jsonl>, TAGS_DIR=<folder with tags_$lang.jsonl>, or TAGS=rule"; exit 2; }
      [ "$tags" = rule ] || [ -f "$tags" ] || { echo "no file $tags"; exit 2; }
    done
    for lang in $LANGS; do
      v=TAGS_$lang; tags=${!v:-${TAGS:-${TAGS_DIR:+$TAGS_DIR/tags_$lang.jsonl}}}
      $PY -m eval.experiments.prosody_goal.l3_eval eval --lang "$lang" --adapter "$ADAPTER" --removal-root "$L3/removal" --tags "$tags" \
        --out "$L3/eval/${RUN:-v20}_$lang" $(gen_args) --stages "$(s=${STAGES:-tts+align+asr+f0}; echo "${s//+/,}")" --reps "${REPS:-1}" \
        --prompt-tags "${PROMPT_TAGS:-aligned}" ${LIMIT:+--limit "$LIMIT"} ${VOICE_LIST:+--voice-list "${VOICE_LIST//+/,}"}
    done
    ;;
  *) echo "unknown MODE=$MODE (removal | pilot_data | pilot | pilot_eval | data | train | eval)"; exit 2 ;;
esac
echo "done mode=$MODE $(date -Is)"
