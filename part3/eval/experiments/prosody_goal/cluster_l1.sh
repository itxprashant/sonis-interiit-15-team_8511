#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 02:30:00
# L1 length model (README "L1 length model"). Code synced by pgoal_sync.sh to $W/prosody_goal/code. Heavy data stays on the cluster: the fit reads the
# study's runs and Track P's aligned utterances in place; only code is synced.
#   MODE=fit    CPU work only (no torch, no GPU use): eval/experiments/prosody_goal/l1_fit.py over $RUNS (the study's stored runs, development voices
#               only) and $LABELS (Track P's p_align/labels, reserved speakers dropped) -> $W/prosody_goal/l1/{model.json,fit_report.md,fit_report.json,phrases.jsonl}.
#               The cluster has no CPU-only standard job (1 GPU minimum), so it asks for the smallest allocation: walltime 00:30 is plenty.
#   MODE=smoke  the study's GPU job on l1_<L1_LANG>_v1 with L1_LIMIT=3 replies, one seed (run l1_<lang>_smoke), then second_asr on its clips: submit -q debug.
#   MODE=run    the study's GPU job on the full table l1_<L1_LANG>_v1 (run l1_<lang>_01), then second_asr transcribe --all (Whisper large-v3) on the same clips.
# Needs $W/prosody_goal/l1/model.json from MODE=fit (afterok) for smoke / run (L1_MODEL).
#
#   fit    submit -l walltime=00:30:00 -N pgoal_l1_fit -v MODE=fit eval/experiments/prosody_goal/cluster_l1.sh
#   smoke  submit -q debug -l walltime=00:30:00 -N pgoal_l1_smoke -v MODE=smoke,L1_LANG=hi eval/experiments/prosody_goal/cluster_l1.sh
#   full   submit -l walltime=02:30:00 -N pgoal_l1_hi -v MODE=run,L1_LANG=hi eval/experiments/prosody_goal/cluster_l1.sh      # Hindi: 1,080 clips (est. 1.4 h + Whisper)
#          submit -l walltime=03:20:00 -N pgoal_l1_ta -v MODE=run,L1_LANG=ta eval/experiments/prosody_goal/cluster_l1.sh      # Tamil: 1,440 clips with the Fj reference arm (est. 2.0 h + Whisper)
#   Resumable: the same command again continues from the ledgers (tts / align / asr / whisper). STAGES=bind,tts,... limits the study job's stages.
# Variables (-v): MODE (fit | smoke | run), L1_LANG (hi | ta), RUN, STAGES, SECOND=0 (no Whisper step), RUNS, LABELS, MODEL, PART2PY (Whisper's python),
# FIT_ARGS (extra l1_fit.py arguments, e.g. a smoke: "--utterance-limit 200 --bootstrap 0 --only-runs prosody_hi_diag_01").
# Output of smoke / run: $W/prosody_goal/runs/$RUN/out (+ $W/prosody_goal/l1/second_$RUN/whisper.jsonl); pull both, then
#   prosody_research.measure <out>; prosody_goal.l1_rule <out> --whisper <whisper.jsonl> [--base Fj (Tamil, the fixed-floor reference)]
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -euo pipefail
W=${W:-/path/to/workdir/member_a}
R=/path/to/workdir
MODE=${MODE:?MODE=fit, smoke or run (submit -v MODE=fit)}
CODE=${CODE:-$W/prosody_goal/code}
PY=${PY:-$R/member_b/envs/eval/bin/python}                                  # the study's TASK_PYTHON
L1=$W/prosody_goal/l1
RUNS=${RUNS:-$W/member_c_part3_prosody/runs}
LABELS=${LABELS:-$W/prosody_goal/p_align/labels}
MODEL=${MODEL:-$L1/model.json}
mkdir -p "$W/logs" "$L1" "$W/cache/tmp"
LOG="$W/logs/pgoal_l1_${MODE}_${L1_LANG:-}_${JOB_ID:-nojob}.log"
exec > >(tee -a "$LOG") 2>&1
echo "mode=$MODE lang=${L1_LANG:-} job=${JOB_ID:-} host=$(hostname) sha=$(cat "$CODE/.synced_sha" 2>/dev/null || echo unknown) $(date -Is)"
if [ -z "${JOB_ID:-}" ]; then echo "this script runs inside a batch job (submit), never on a login node"; exit 2; fi

set +u                                                                       # the module / conda scripts read unset variables
source /etc/profile.d/modules.sh
module load cuda/12.6
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$CODE" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONHASHSEED=4
export PATH="${PY%/*}:$PATH"
cd "$CODE"

if [ "$MODE" = fit ]; then
  export TMPDIR=$W/cache/tmp XDG_CACHE_HOME=$W/cache/xdg MPLCONFIGDIR=$W/cache/matplotlib PYTHONPYCACHEPREFIX=$W/cache/pycache
  [ -d "$RUNS" ] || { echo "no study runs at $RUNS"; exit 2; }
  [ -d "$LABELS" ] || { echo "no Track P labels at $LABELS"; exit 2; }
  python -c "import numpy; from eval.experiments.prosody_goal import l1_fit, l1_length; print('imports ok, numpy', numpy.__version__)"
  python -m eval.experiments.prosody_goal.l1_fit --runs "$RUNS" --labels "$LABELS" --out "$L1" ${FIT_ARGS:-}
  ls -l "$L1"
  echo "done mode=$MODE $(date -Is)"
  exit 0
fi

L1_LANG=${L1_LANG:?L1_LANG=hi or ta (submit -v L1_LANG=hi)}
case "$L1_LANG" in ta|hi) ;; *) echo "L1_LANG must be ta or hi"; exit 2 ;; esac
case "$MODE" in
  smoke) DEFAULT_RUN=l1_${L1_LANG}_smoke; export L1_LIMIT=3 L1_REPS=1 ;;   # the first 3 replies, one seed: another digest, another run folder
  run)   DEFAULT_RUN=l1_${L1_LANG}_01 ;;
  *) echo "MODE must be fit, smoke or run"; exit 2 ;;
esac
RUN=${RUN:-$DEFAULT_RUN}
TABLE=l1_${L1_LANG}_v1
RUN_DIR=$W/prosody_goal/runs/$RUN
[ -s "$MODEL" ] || { echo "no L1 model at $MODEL: run MODE=fit first"; exit 2; }
export L1_MODEL=$MODEL
mkdir -p "$RUN_DIR"
export XDG_CACHE_HOME="$RUN_DIR/cache" HF_HOME="$RUN_DIR/cache/hf" TORCH_HOME="$RUN_DIR/cache/torch" TORCH_EXTENSIONS_DIR="$RUN_DIR/cache/extensions"
export TRITON_CACHE_DIR="$RUN_DIR/cache/triton" CUDA_CACHE_PATH="$RUN_DIR/cache/cuda" NUMBA_CACHE_DIR="$RUN_DIR/cache/numba"
export MPLCONFIGDIR="$RUN_DIR/cache/matplotlib" PYTHONPYCACHEPREFIX="$RUN_DIR/cache/pycache" TMPDIR="$RUN_DIR/cache/tmp"
mkdir -p "$TMPDIR"
cp "$MODEL" "$RUN_DIR/l1_model.json"                                       # the exact model this run used

# the study's manifest (what campaign.py wrote for its runs), pointed at this run's own workspace
cat > "$RUN_DIR/manifest.json" <<JSON
{"git_sha": "$(cat "$CODE/.synced_sha" 2>/dev/null || echo unknown)", "seed": 4, "remote_workspace": "$W/prosody_goal",
 "models": {"aligner": "$R/models/mms-1b-all", "asr": "$R/models/indic-transcribe-core", "tts": "$R/models/omnivoice"},
 "data": {"voices": "$W/member_c_part3_prosody/assets/voices",
          "natural": {"hi": "$R/data/indictts_hindi/data", "ta": "$R/data/indictts_tamil/data"},
          "omnivoice_packages": {"part2_omni_env": "$R/t1_omnivoice_lora/.venv-omni/lib/python3.13/site-packages/omnivoice",
                                 "part3_eval_env": "$R/member_b/envs/eval/lib/python3.13/site-packages/omnivoice"}}}
JSON
export RESEARCH_MANIFEST="$RUN_DIR/manifest.json" RESEARCH_OUT="$RUN_DIR/out"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python -m eval.experiments.prosody_research.design "$TABLE"                # the table's size and digests, in the log
python -m eval.experiments.prosody_goal.design_goal size --table "$TABLE"  # calls per arm and the GPU-time estimate
python -m eval.experiments.prosody_research.job --design "$TABLE" --out "$RUN_DIR/out" ${STAGES:+--stages "$STAGES"}

# the study's second recogniser (second_asr.py: Whisper large-v3 in Part 2's environment) over every reply clip of the run, for "facts heard, non-inferior under the
# second recogniser"; a separate GPU step, in this job. Falls back to the study's python when Part 2's environment is not there.
if [ "${SECOND:-1}" != 0 ]; then
  PART2PY=${PART2PY:-$R/t1_omnivoice_lora/.venv-omni/bin/python}
  [ -x "$PART2PY" ] || PART2PY=$PY
  echo "second recogniser with $PART2PY"
  "$PART2PY" -m eval.experiments.prosody_research.second_asr transcribe --runs "$RUN" --all --out "$L1/second_$RUN"
fi
echo "done run=$RUN $(date -Is)"
