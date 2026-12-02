#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 01:30:00
# A4, the router (README "A4. Router"): router-pool voice prompts, prompt features, and the study's GPU job (eval/experiments/prosody_research/job.py)
# on the request table a4_<A4_LANG>_v1 (design_goal.py): arms F (fast path) and S (slow path, HtW331) in 12 voices. Code synced by pgoal_sync.sh to
# $W/prosody_goal/code. Everything is built from files already on the cluster (no audio is uploaded). Environment: the study's own, as cluster_a1.sh.
#
#   0  (once, first)  the relaxed router prompts need the alignment job's MODE=router rerun (cluster_p_align.sh moves the old $OUT/router aside):
#        submit -q debug -l walltime=00:30:00 -N pgoal_p_router -v MODE=router eval/experiments/prosody_goal/cluster_p_align.sh
#   1  router_prompts  (debug, CPU work) joins the exported utterances into $W/prosody_goal/voices/router/rt_<lang>_<k>.wav + voices.json + build.json
#        submit -q debug -l walltime=00:20:00 -N pgoal_a4_prompts -v MODE=router_prompts eval/experiments/prosody_goal/cluster_a4.sh
#   2  features        (debug, CPU work) the three prompt features of every voice -> $W/prosody_goal/runs/a4_features.json (pull it)
#        submit -q debug -l walltime=00:20:00 -N pgoal_a4_features -v MODE=features eval/experiments/prosody_goal/cluster_a4.sh
#        (after a smoke or run, BIND=<run>/out/bind.json puts the job's own seconds_per_weight into the file; rerun the step)
#   3  smoke           (debug, GPU) 3 replies x 12 voices x 2 arms + calibration, one language
#        submit -q debug -l walltime=00:40:00 -N pgoal_a4_smoke -v MODE=smoke,A4_LANG=ta eval/experiments/prosody_goal/cluster_a4.sh
#   4  run             (standard) one job per language; est. 0.8 h of GPU time (hi) / 0.85 h (ta): walltime 01:30:00 gives 1.8x
#        submit -l walltime=01:30:00 -N pgoal_a4_hi -v MODE=run,A4_LANG=hi eval/experiments/prosody_goal/cluster_a4.sh
#        submit -l walltime=01:30:00 -N pgoal_a4_ta -v MODE=run,A4_LANG=ta eval/experiments/prosody_goal/cluster_a4.sh
#   Resumable: the same command again continues from the ledgers. STAGES=bind,tts,... limits the job's stages.
# Variables (-v): MODE, A4_LANG (ta | hi; smoke / run), RUN (default a4_<A4_LANG>_01; the smoke: a4_<A4_LANG>_smoke), A4_LIMIT (first N replies; the smoke: 3),
#   STAGES, BIND. Output: $W/prosody_goal/runs/$RUN/out (pull it with $W/prosody_goal/voices/voices.json and a4_features.json; then
#   prosody_research.measure <out>; prosody_goal.a4_rule --run <lang>=<out> --features a4_features.json).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -euo pipefail
W=${W:-/path/to/workdir/member_a}
R=/path/to/workdir
MODE=${MODE:?MODE=router_prompts | features | smoke | run (submit -v MODE=...)}
CODE=${CODE:-$W/prosody_goal/code}
PY=${PY:-$R/member_b/envs/eval/bin/python}                                  # the study's TASK_PYTHON
VOICES_DIR=$W/prosody_goal/voices
ASSETS=${ASSETS:-$W/member_c_part3_prosody/assets/voices}                # the study's prompts, read only
FEATURES_OUT=${FEATURES_OUT:-$W/prosody_goal/runs/a4_features.json}
mkdir -p "$W/logs" "$VOICES_DIR" "$W/prosody_goal/runs"
case "$MODE" in
  smoke) A4_LANG=${A4_LANG:?A4_LANG=ta or hi}; A4_LIMIT=${A4_LIMIT:-3}; RUN=${RUN:-a4_${A4_LANG}_smoke} ;;
  run)   A4_LANG=${A4_LANG:?A4_LANG=ta or hi}; RUN=${RUN:-a4_${A4_LANG}_01} ;;
  router_prompts|features) RUN=a4_${MODE} ;;
  *) echo "MODE must be router_prompts, features, smoke or run"; exit 2 ;;
esac
LOG="$W/logs/pgoal_a4_${RUN}_${JOB_ID:-nojob}.log"
exec > >(tee -a "$LOG") 2>&1
echo "mode=$MODE run=$RUN lang=${A4_LANG:-} job=${JOB_ID:-} host=$(hostname) sha=$(cat "$CODE/.synced_sha" 2>/dev/null || echo unknown) $(date -Is)"
if [ -z "${JOB_ID:-}" ]; then echo "this script runs inside a batch job (submit), never on a login node"; exit 2; fi

set +u                                                                       # the module scripts read unset variables
source /etc/profile.d/modules.sh
module load cuda/12.6
set -u
RUN_DIR=$W/prosody_goal/runs/$RUN
mkdir -p "$RUN_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$CODE" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export XDG_CACHE_HOME="$RUN_DIR/cache" HF_HOME="$RUN_DIR/cache/hf" TORCH_HOME="$RUN_DIR/cache/torch" TORCH_EXTENSIONS_DIR="$RUN_DIR/cache/extensions"
export TRITON_CACHE_DIR="$RUN_DIR/cache/triton" CUDA_CACHE_PATH="$RUN_DIR/cache/cuda" NUMBA_CACHE_DIR="$RUN_DIR/cache/numba"
export MPLCONFIGDIR="$RUN_DIR/cache/matplotlib" PYTHONPYCACHEPREFIX="$RUN_DIR/cache/pycache" TMPDIR="$RUN_DIR/cache/tmp"
mkdir -p "$TMPDIR"
export PATH="${PY%/*}:$PATH"
export A4_VOICES="$VOICES_DIR/voices.json"                                   # the router voices: design.voices() adds them to the study's
cd "$CODE"
# the FLEURS control prompts (voices.json root "code": eval/runner/ref_voices/*.wav) are not in the synced code (pgoal_sync.sh leaves out *.wav): copy them cluster-side
REF=eval/runner/ref_voices
for f in ref_hi.wav ref_ta.wav; do [ -s "$CODE/$REF/$f" ] || { mkdir -p "$CODE/$REF"; cp "$W/rime/$REF/$f" "$CODE/$REF/$f"; }; done

case "$MODE" in
  router_prompts)
    [ -f "$W/prosody_goal/p_align/manifest_router/router_prompts.json" ] || { echo "no router_prompts.json: run cluster_p_align.sh MODE=router first"; exit 2; }
    python -m eval.experiments.prosody_goal.a4_voices build --p-align "$W/prosody_goal/p_align" --out "$VOICES_DIR"
    ls -l "$VOICES_DIR" "$VOICES_DIR/router"
    ;;
  features)
    [ -f "$A4_VOICES" ] || { echo "no $A4_VOICES: run MODE=router_prompts first"; exit 2; }
    python -m eval.experiments.prosody_goal.a4_voices features --voices-root "$ASSETS" --code-root "$CODE" --out "$FEATURES_OUT" ${BIND:+--bind "$BIND"}
    echo "features -> $FEATURES_OUT"
    ;;
  smoke|run)
    [ -f "$A4_VOICES" ] || { echo "no $A4_VOICES: run MODE=router_prompts first"; exit 2; }
    case "$A4_LANG" in ta|hi) ;; *) echo "A4_LANG must be ta or hi"; exit 2 ;;  esac
    [ "$MODE" != smoke ] || export A4_LIMIT                                  # the table's first N replies only: another digest, another run folder
    cat > "$RUN_DIR/manifest.json" <<JSON
{"git_sha": "$(cat "$CODE/.synced_sha" 2>/dev/null || echo unknown)", "seed": 4, "remote_workspace": "$W/prosody_goal",
 "models": {"aligner": "$R/models/mms-1b-all", "asr": "$R/models/indic-transcribe-core", "tts": "$R/models/omnivoice"},
 "data": {"voices": "$ASSETS",
          "natural": {"hi": "$R/data/indictts_hindi/data", "ta": "$R/data/indictts_tamil/data"},
          "omnivoice_packages": {"part2_omni_env": "$R/t1_omnivoice_lora/.venv-omni/lib/python3.13/site-packages/omnivoice",
                                 "part3_eval_env": "$R/member_b/envs/eval/lib/python3.13/site-packages/omnivoice"}}}
JSON
    export RESEARCH_MANIFEST="$RUN_DIR/manifest.json" RESEARCH_OUT="$RUN_DIR/out"
    python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
    python -m eval.experiments.prosody_research.design "a4_${A4_LANG}_v1"      # the table's size and digests, in the log
    python -m eval.experiments.prosody_research.job --design "a4_${A4_LANG}_v1" --out "$RUN_DIR/out" ${STAGES:+--stages "$STAGES"}
    ;;
esac
echo "done mode=$MODE run=$RUN $(date -Is)"
