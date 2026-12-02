#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 02:30:00
# S5 (README "S5 confirmation", Amendment S5-1): A (current handoff), B (the study's best) and C1 (hi PP, ta SPEED) on cases_<lang>_v17, the Part 2 speaker and the
# three held-out slow voices, three seeds; the table s5_<S5_LANG>_v1 (design_goal.py). Code synced by pgoal_sync.sh to $W/prosody_goal/code. Environment as cluster_p6.sh.
#   MODE=infer  Hindi only: the P model (ft_p, as P6) over the handoff of every reply of cases_hi_v17 (p_infer.py --cases hi_v17):
#               $W/prosody_goal/p_infer/p_pauses_hi_v17.jsonl (the P model's environment, as cluster_p6.sh). Run before the hi smoke / run (afterok).
#   MODE=smoke  S5_LANG, LIMIT (default 3 replies, round-robin over fact / medium / control), one seed, RUN default s5_<lang>_smoke (another digest).
#   MODE=run    S5_LANG: the full table. RUN default s5_<lang>_01.
#   MODE=pack   S5_LANG: CPU step: the E5 listening packs from the finished run (e5_pack.py build) into $W/prosody_goal/packs/e5_<lang>/ (two HTML files, no key) and the
#               private key $W/prosody_goal/packs/key_e5_<lang>.json (outside the pack folder). Pull both; the key never goes to a rater.
#
#   infer  submit -q standard -l walltime=00:15:00 -N pgoal_s5_infer -v MODE=infer eval/experiments/prosody_goal/cluster_s5.sh
#   smoke  submit -q debug -l walltime=00:30:00 -N pgoal_s5_smoke_hi -v MODE=smoke,S5_LANG=hi eval/experiments/prosody_goal/cluster_s5.sh
#          submit -q debug -l walltime=00:30:00 -N pgoal_s5_smoke_ta -v MODE=smoke,S5_LANG=ta eval/experiments/prosody_goal/cluster_s5.sh
#   full   submit -l walltime=02:30:00 -N pgoal_s5_hi -v MODE=run,S5_LANG=hi eval/experiments/prosody_goal/cluster_s5.sh      (est. 1.6 h of GPU: 'size' line in the log)
#          submit -l walltime=02:00:00 -N pgoal_s5_ta -v MODE=run,S5_LANG=ta eval/experiments/prosody_goal/cluster_s5.sh      (est. 1.35 h)
#   pack   submit -q debug -l select=1:ncpus=4:mem=16G -l walltime=00:15:00 -N pgoal_s5_pack_hi -v MODE=pack,S5_LANG=hi eval/experiments/prosody_goal/cluster_s5.sh
#   Resumable: the same command again continues from the ledgers. STAGES=bind,tts,... limits the job's stages.
# Variables (-v): MODE (infer | smoke | run | pack), S5_LANG (ta | hi), RUN, LIMIT, STAGES, P_PAUSES (default $W/prosody_goal/p_infer/p_pauses_hi_v17.jsonl), CKPT, TAGGER, ENCODER (infer).
# After a run (pulled): prosody_research.measure <out>; prosody_goal.s5_rule <out> [--speaker <speaker.jsonl>].
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -euo pipefail
W=${W:-/path/to/workdir/member_a}
R=/path/to/workdir
MODE=${MODE:?MODE=infer, smoke, run or pack (submit -v MODE=run,S5_LANG=hi)}
CODE=${CODE:-$W/prosody_goal/code}
P_PAUSES=${P_PAUSES:-$W/prosody_goal/p_infer/p_pauses_hi_v17.jsonl}
mkdir -p "$W/logs" "$W/cache/tmp"
case "$MODE" in
  infer) S5_LANG=hi; RUN=s5_infer ;;
  smoke) S5_LANG=${S5_LANG:?S5_LANG=ta or hi}; LIMIT=${LIMIT:-3}; RUN=${RUN:-s5_${S5_LANG}_smoke} ;;
  run|pack) S5_LANG=${S5_LANG:?S5_LANG=ta or hi}; RUN=${RUN:-s5_${S5_LANG}_01} ;;
  *) echo "MODE must be infer, smoke, run or pack"; exit 2 ;;
esac
case "$S5_LANG" in ta|hi) ;; *) echo "S5_LANG must be ta or hi"; exit 2 ;; esac
LOG="$W/logs/pgoal_s5_${MODE}_${RUN}_${JOB_ID:-nojob}.log"
exec > >(tee -a "$LOG") 2>&1
echo "mode=$MODE run=$RUN lang=$S5_LANG job=${JOB_ID:-} host=$(hostname) sha=$(cat "$CODE/.synced_sha" 2>/dev/null || echo unknown) limit=${LIMIT:-} $(date -Is)"
if [ -z "${JOB_ID:-}" ]; then echo "this script runs inside a batch job (submit), never on a login node"; exit 2; fi

if [ "$MODE" = infer ]; then
  CKPT=${CKPT:-$W/prosody_goal/p_model/ckpt/ft_p}
  TAGGER=${TAGGER:-$W/tagger_v5/runs/e2_v5_plus_v1}                          # the promoted tagger (P5's encoder)
  ENCODER=${ENCODER:-$R/tagger_heads_a100/muril-base-cased}
  OUT=$W/prosody_goal/p_infer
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
  python -m eval.experiments.prosody_goal.p_infer --cases hi_v17 --ckpt "$CKPT" --tagger "$TAGGER" --encoder "$ENCODER" --out "$OUT"
  ls -l "$OUT/p_pauses_hi_v17.jsonl"
  echo "done mode=$MODE $(date -Is)"
  exit 0
fi

TABLE=s5_${S5_LANG}_v1
PY=${PY:-$R/member_b/envs/eval/bin/python}                                  # the study's TASK_PYTHON
RUN_DIR=$W/prosody_goal/runs/$RUN
mkdir -p "$RUN_DIR"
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
# the FLEURS control prompts are not in the synced code (pgoal_sync.sh leaves out *.wav); the table's voices are the Part 2 speaker and the held-out slow voices, but the voice
# registry names them, so the copy is kept as in cluster_a4.sh
REF=eval/runner/ref_voices
for f in ref_hi.wav ref_ta.wav; do [ -s "$CODE/$REF/$f" ] || { mkdir -p "$CODE/$REF"; cp "$W/rime/$REF/$f" "$CODE/$REF/$f" 2>/dev/null || true; }; done

# the study's manifest (what campaign.py wrote for its runs), pointed at this run's own workspace
cat > "$RUN_DIR/manifest.json" <<JSON
{"git_sha": "$(cat "$CODE/.synced_sha" 2>/dev/null || echo unknown)", "seed": 4, "remote_workspace": "$W/prosody_goal",
 "models": {"aligner": "$R/models/mms-1b-all", "asr": "$R/models/indic-transcribe-core", "tts": "$R/models/omnivoice"},
 "data": {"voices": "$W/member_c_part3_prosody/assets/voices",
          "natural": {"hi": "$R/data/indictts_hindi/data", "ta": "$R/data/indictts_tamil/data"},
          "omnivoice_packages": {"part2_omni_env": "$R/t1_omnivoice_lora/.venv-omni/lib/python3.13/site-packages/omnivoice",
                                 "part3_eval_env": "$R/member_b/envs/eval/lib/python3.13/site-packages/omnivoice"}}}
JSON

if [ "$MODE" = pack ]; then
  OUT=$RUN_DIR/out
  [ -d "$OUT/wav" ] || { echo "no finished run at $OUT"; exit 2; }
  PACKS=$W/prosody_goal/packs
  mkdir -p "$PACKS"
  python -m eval.experiments.prosody_goal.e5_pack build "$OUT" --lang "$S5_LANG" --dest "$PACKS/e5_${S5_LANG}" --key "$PACKS/key_e5_${S5_LANG}.json"
  ls -l "$PACKS/e5_${S5_LANG}" "$PACKS/key_e5_${S5_LANG}.json"
  echo "done mode=$MODE run=$RUN $(date -Is)"
  exit 0
fi

export RESEARCH_MANIFEST="$RUN_DIR/manifest.json" RESEARCH_OUT="$RUN_DIR/out"
if [ "$S5_LANG" = hi ]; then
  export P_PAUSES
  [ -e "$P_PAUSES" ] || { echo "no $P_PAUSES: run MODE=infer first"; exit 2; }
fi
if [ "$MODE" = smoke ]; then export S5_LIMIT=$LIMIT; fi                      # the first N replies round-robin over kinds, one seed: another digest and run folder
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -m eval.experiments.prosody_research.design "$TABLE"                # the table's size and digests, in the log
python -m eval.experiments.prosody_goal.design_goal size --table "$TABLE"  # calls per arm and the GPU-time estimate
python -m eval.experiments.prosody_research.job --design "$TABLE" --out "$RUN_DIR/out" ${STAGES:+--stages "$STAGES"}
echo "done mode=$MODE run=$RUN $(date -Is)"
