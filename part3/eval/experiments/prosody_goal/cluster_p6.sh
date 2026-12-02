#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 01:00:00
# P6 and L2 (README "P6 extrinsic gate", Amendment P6-1; "L2"), Hindi only (P5 failed in Tamil). Code synced by pgoal_sync.sh to $W/prosody_goal/code.
#   MODE=infer  the P model (ft_p, the checkpoint P5's verdict used) over the handoff of every reply of cases_hi_v21, hi_v22, hi_v18 (p_infer.py):
#               $W/prosody_goal/p_infer/p_pauses_<set>.jsonl. The P model's environment (as cluster_p_model.sh).
#   MODE=p6     the study's GPU job (prosody_research/job.py) on the table p6_hi_v1 (arms A, R, PP; 4 voices x 3 seeds), reading P_PAUSES.
#   MODE=l2     the same on l2_hi_v1 (arms R, R2). The study's environment (as cluster_a1.sh).
# Output of p6 / l2: $W/prosody_goal/runs/$RUN/out (default RUN p6_hi_01 / l2_hi_01); pull it, then
#   prosody_research.measure <out>; p6_rule <out> [--speaker <speaker.jsonl>] | l2_rule <out>; p7_pack build <out> ...
# Order: infer first (afterok for p6 / l2). smoke: LIMIT=N replies (first N of the sets), one seed, another run folder and digest.
#
#   infer  submit -l walltime=00:20:00 -N pgoal_p_infer -v MODE=infer eval/experiments/prosody_goal/cluster_p6.sh
#   smoke  submit -q debug -l walltime=00:30:00 -N pgoal_p6_smoke -v MODE=p6,LIMIT=3,RUN=p6_hi_smoke eval/experiments/prosody_goal/cluster_p6.sh
#          submit -q debug -l walltime=00:30:00 -N pgoal_l2_smoke -v MODE=l2,LIMIT=3,RUN=l2_hi_smoke eval/experiments/prosody_goal/cluster_p6.sh
#   full   submit -l walltime=HH:MM:00 -N pgoal_p6 -v MODE=p6 eval/experiments/prosody_goal/cluster_p6.sh      (walltime: the 'size' line the job prints)
#          submit -l walltime=HH:MM:00 -N pgoal_l2 -v MODE=l2 eval/experiments/prosody_goal/cluster_p6.sh
#   Resumable: the same command again continues from the ledgers. STAGES=bind,tts,... limits the job's stages.
# Variables (-v): MODE (infer | p6 | l2), RUN, LIMIT, STAGES, P_PAUSES (default $W/prosody_goal/p_infer), CKPT (default the fine-tuned P: $W/prosody_goal/p_model/ckpt/ft_p),
# TAGGER, ENCODER (infer).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -euo pipefail
W=${W:-/path/to/workdir/member_a}
R=/path/to/workdir
MODE=${MODE:?MODE=infer, p6 or l2 (submit -v MODE=p6)}
CODE=${CODE:-$W/prosody_goal/code}
P_PAUSES=${P_PAUSES:-$W/prosody_goal/p_infer}
mkdir -p "$W/logs" "$W/cache/tmp"
LOG="$W/logs/pgoal_p6_${MODE}_${RUN:-}_${JOB_ID:-nojob}.log"
exec > >(tee -a "$LOG") 2>&1
echo "mode=$MODE job=${JOB_ID:-} host=$(hostname) sha=$(cat "$CODE/.synced_sha" 2>/dev/null || echo unknown) limit=${LIMIT:-} $(date -Is)"
if [ -z "${JOB_ID:-}" ]; then echo "this script runs inside a batch job (submit), never on a login node"; exit 2; fi

if [ "$MODE" = infer ]; then
  CKPT=${CKPT:-$W/prosody_goal/p_model/ckpt/ft_p}
  TAGGER=${TAGGER:-$W/tagger_v5/runs/e2_v5_plus_v1}                          # the promoted tagger (P5's encoder)
  ENCODER=${ENCODER:-$R/tagger_heads_a100/muril-base-cased}
  OUT=$W/prosody_goal/p_infer${LIMIT:+_smoke}
  [ -f "$CKPT/model.pt" ] || { echo "no P checkpoint at $CKPT"; exit 2; }
  [ -d "$TAGGER" ] || { echo "TAGGER folder missing: $TAGGER"; exit 2; }
  set +u                                                                       # conda's activate.d scripts read unset variables
  source /etc/profile.d/modules.sh; module load cuda/13.0
  source /path/to/anaconda3/etc/profile.d/conda.sh
  conda activate /path/to/anaconda3/envs/main
  source /path/to/workdir/tagger_heads_a100/.venv/bin/activate     # transformers 4.57.6 first on the path
  set -u
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
  export PGOAL_WORKSPACE=$W/prosody_goal PYTHONPATH=$CODE OMP_NUM_THREADS=4 TMPDIR=$W/cache/tmp XDG_CACHE_HOME=$W/cache/xdg HF_HOME=$W/cache/hf
  cd "$CODE"
  python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
  python -c "from eval.experiments.prosody_goal import design_goal, p_plan, p_infer; print('imports ok')"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
  python -m eval.experiments.prosody_goal.p_infer --cases hi_v21 hi_v22 hi_v18 --ckpt "$CKPT" --tagger "$TAGGER" --encoder "$ENCODER" \
    --out "$OUT" ${LIMIT:+--limit "$LIMIT"}
  ls -l "$OUT"
  echo "done mode=$MODE $(date -Is)"
  exit 0
fi

case "$MODE" in
  p6) TABLE=p6_hi_v1; DEFAULT_RUN=p6_hi_01 ;;
  l2) TABLE=l2_hi_v1; DEFAULT_RUN=l2_hi_01 ;;
  *) echo "MODE must be infer, p6 or l2"; exit 2 ;;
esac
RUN=${RUN:-$DEFAULT_RUN}
RUN_DIR=$W/prosody_goal/runs/$RUN
PY=${PY:-$R/member_b/envs/eval/bin/python}                                  # the study's TASK_PYTHON
mkdir -p "$RUN_DIR"
[ -n "$(ls "$P_PAUSES"/p_pauses_*.jsonl 2>/dev/null)" ] || { echo "no p_pauses_*.jsonl in $P_PAUSES: run MODE=infer first"; exit 2; }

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
export P_PAUSES
if [ -n "${LIMIT:-}" ]; then export P6_LIMIT=$LIMIT P6_REPS=1; fi            # a smoke: the first N replies, one seed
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

python -m eval.experiments.prosody_research.design "$TABLE"                # the table's size and digests, in the log
python -m eval.experiments.prosody_goal.design_goal size --table "$TABLE"  # calls per arm and the GPU-time estimate
python -m eval.experiments.prosody_research.job --design "$TABLE" --out "$RUN_DIR/out" ${STAGES:+--stages "$STAGES"}
echo "done run=$RUN $(date -Is)"
