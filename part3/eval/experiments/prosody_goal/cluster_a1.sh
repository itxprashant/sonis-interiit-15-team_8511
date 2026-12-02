#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 02:30:00
# A1, the probe of never-varied controls (README "A1"): the prosody study's GPU job (eval/experiments/prosody_research/job.py) on the
# request table a1_<A1_LANG>_v1 (eval/experiments/prosody_goal/design_goal.py). Code synced by pgoal_sync.sh to $W/prosody_goal/code.
# The environment is the study's own (job.sh of its runs): the Part 3 eval env, cuda/12.6, offline. One job per language.
#
#   smoke  submit -q debug -l walltime=00:40:00 -N pgoal_a1_smoke -v A1_LANG=ta,A1_LIMIT=3,RUN=a1_ta_smoke eval/experiments/prosody_goal/cluster_a1.sh
#   full   submit -l walltime=02:30:00 -N pgoal_a1_ta -v A1_LANG=ta eval/experiments/prosody_goal/cluster_a1.sh      # Tamil: 998 clips
#          submit -l walltime=02:00:00 -N pgoal_a1_hi -v A1_LANG=hi eval/experiments/prosody_goal/cluster_a1.sh      # Hindi: 874 clips
#   Resumable: the same command again continues from the ledgers (tts / align / asr). STAGES=bind,tts,... limits the job's stages.
# Variables (-v): A1_LANG (ta | hi, required), RUN (default a1_<A1_LANG>_01), A1_LIMIT (first N replies: a smoke), STAGES.
# Output: $W/prosody_goal/runs/$RUN/out (pull it, then: prosody_research.measure <out>; prosody_goal.a1_report <out>).
# Tamil first builds the E_ta lookup (IndicXlit top-1 of the English words) into the run folder, once.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -euo pipefail
W=${W:-/path/to/workdir/member_a}
R=/path/to/workdir
A1_LANG=${A1_LANG:?A1_LANG=ta or hi (submit -v A1_LANG=ta)}
RUN=${RUN:-a1_${A1_LANG}_01}
CODE=${CODE:-$W/prosody_goal/code}
RUN_DIR=$W/prosody_goal/runs/$RUN
PY=${PY:-$R/member_b/envs/eval/bin/python}                                  # the study's TASK_PYTHON
XLIT=${XLIT:-$R/member_b/models/indicxlit}
mkdir -p "$W/logs" "$RUN_DIR"
LOG="$W/logs/pgoal_a1_${RUN}_${JOB_ID:-nojob}.log"
exec > >(tee -a "$LOG") 2>&1
echo "run=$RUN lang=${A1_LANG} job=${JOB_ID:-} host=$(hostname) sha=$(cat "$CODE/.synced_sha" 2>/dev/null || echo unknown) $(date -Is)"
if [ -z "${JOB_ID:-}" ]; then echo "this script runs inside a batch job (submit), never on a login node"; exit 2; fi
case "${A1_LANG}" in ta|hi) ;; *) echo "A1_LANG must be ta or hi"; exit 2 ;; esac

set +u                                                                       # the module scripts read unset variables
source /etc/profile.d/modules.sh
module load cuda/12.6
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$CODE" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export XDG_CACHE_HOME="$RUN_DIR/cache" HF_HOME="$RUN_DIR/cache/hf" TORCH_HOME="$RUN_DIR/cache/torch" TORCH_EXTENSIONS_DIR="$RUN_DIR/cache/extensions"
export TRITON_CACHE_DIR="$RUN_DIR/cache/triton" CUDA_CACHE_PATH="$RUN_DIR/cache/cuda" NUMBA_CACHE_DIR="$RUN_DIR/cache/numba"
export MPLCONFIGDIR="$RUN_DIR/cache/matplotlib" PYTHONPYCACHEPREFIX="$RUN_DIR/cache/pycache" TMPDIR="$RUN_DIR/cache/tmp"
mkdir -p "$TMPDIR"
export PATH="${PY%/*}:$PATH"
cd "$CODE"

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

if [ "${A1_LANG}" = ta ]; then                                                    # E_ta's lookup: once per run folder
  export A1_ETL="$RUN_DIR/a1_etl_ta.json"
  [ -s "$A1_ETL" ] || python -m eval.experiments.prosody_goal.design_goal etl --xlit-dir "$XLIT" --out "$A1_ETL"
fi
python -m eval.experiments.prosody_research.design "a1_${A1_LANG}_v1"            # the table's size and digests, in the log
python -m eval.experiments.prosody_research.job --design "a1_${A1_LANG}_v1" --out "$RUN_DIR/out" ${STAGES:+--stages "$STAGES"}
echo "done run=$RUN $(date -Is)"
