#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 01:00:00
# The next block's probes N1-N4 (README "Next block (29 Nov 2026)", Amendment N-1): the study's GPU job (eval/experiments/prosody_research/job.py) on the request table
# <N_PROBE>_<N_LANG>_v1 (design_goal.py). Exploratory: one seed. Code synced by pgoal_sync.sh to $W/prosody_goal/code. Environment as cluster_s5.sh.
#   N_PROBE  n1 (questions) | n2 (readings) | n3 (Tamil plan shape; ta only) | n4 (prompt and flatness)      N_LANG  hi | ta
#   MODE=smoke    N_LIMIT replies (default 4; n1: whole question + twin pairs, n2: doubled-code and long-compound replies alternately), RUN default <probe>_<lang>_smoke
#   MODE=run      the full table. RUN default <probe>_<lang>_01  ($W/prosody_goal/runs/<probe>_<lang>_01)
#   MODE=speaker  n4 (any run): ECAPA (speaker_check embed, Part 2's environment, GPU) of the finished run's clips against the enrollment alone
#                 -> $W/prosody_goal/n/spk_<RUN>/speaker.jsonl. Pull it, then n_report --speaker.
#   MODE=pack     CPU step: n1 / n4 -> the PS-form pack (n_pack.py ps), n2 / n3 -> the A/B pack (n_pack.py ab), from the finished run, into $W/prosody_goal/packs/n_<probe>_<lang>/
#                 and the private key $W/prosody_goal/packs/key_n_<probe>_<lang>.json (outside the pack folder). Pull both; the key never goes to a rater.
#
#   smoke  submit -q debug -l walltime=00:30:00 -N pgoal_n_smoke_n1_hi -v MODE=smoke,N_PROBE=n1,N_LANG=hi eval/experiments/prosody_goal/cluster_n.sh
#   run    submit -l walltime=00:45:00 -N pgoal_n_n1_hi -v MODE=run,N_PROBE=n1,N_LANG=hi eval/experiments/prosody_goal/cluster_n.sh        (est. 0.2 h of GPU: 'size' line in the log)
#   speaker submit -q debug -l walltime=00:30:00 -N pgoal_n_spk_n4_hi -v MODE=speaker,N_PROBE=n4,N_LANG=hi eval/experiments/prosody_goal/cluster_n.sh
#   pack   submit -q debug -l select=1:ncpus=4:mem=16G -l walltime=00:15:00 -N pgoal_n_pack_n1_hi -v MODE=pack,N_PROBE=n1,N_LANG=hi eval/experiments/prosody_goal/cluster_n.sh
#   Resumable: the same command again continues from the ledgers. STAGES=bind,tts,... limits the job's stages.
# Variables (-v): MODE (smoke | run | speaker | pack), N_PROBE, N_LANG, RUN, N_LIMIT (smoke), STAGES, PART2PY (speaker), VOICES_ROOT (pack).
# After a run (pulled): python -m eval.experiments.prosody_goal.n_report <out> --probe <probe> [--speaker speaker.jsonl --run <RUN>]
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -euo pipefail
W=${W:-/path/to/workdir/member_a}
R=/path/to/workdir
MODE=${MODE:?MODE=smoke, run, speaker or pack (submit -v MODE=run,N_PROBE=n1,N_LANG=hi)}
N_PROBE=${N_PROBE:?N_PROBE=n1, n2, n3 or n4}
N_LANG=${N_LANG:?N_LANG=hi or ta}
CODE=${CODE:-$W/prosody_goal/code}
case "$N_PROBE" in n1|n2|n3|n4) ;; *) echo "N_PROBE must be n1, n2, n3 or n4"; exit 2 ;; esac
case "$N_LANG" in ta|hi) ;; *) echo "N_LANG must be ta or hi"; exit 2 ;; esac
if [ "$N_PROBE" = n3 ] && [ "$N_LANG" != ta ]; then echo "n3 is Tamil only"; exit 2; fi
case "$MODE" in
  smoke) N_LIMIT=${N_LIMIT:-4}; RUN=${RUN:-${N_PROBE}_${N_LANG}_smoke} ;;
  run|speaker|pack) RUN=${RUN:-${N_PROBE}_${N_LANG}_01} ;;
  *) echo "MODE must be smoke, run, speaker or pack"; exit 2 ;;
esac
mkdir -p "$W/logs" "$W/cache/tmp"
LOG="$W/logs/pgoal_n_${MODE}_${RUN}_${JOB_ID:-nojob}.log"
exec > >(tee -a "$LOG") 2>&1
echo "mode=$MODE run=$RUN probe=$N_PROBE lang=$N_LANG job=${JOB_ID:-} host=$(hostname) sha=$(cat "$CODE/.synced_sha" 2>/dev/null || echo unknown) limit=${N_LIMIT:-} $(date -Is)"
if [ -z "${JOB_ID:-}" ]; then echo "this script runs inside a batch job (submit), never on a login node"; exit 2; fi

TABLE=${N_PROBE}_${N_LANG}_v1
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
# the FLEURS control prompts are not in the synced code (pgoal_sync.sh leaves out *.wav); the voice registry names them, so the copy is kept as in cluster_s5.sh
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
  case "$N_PROBE" in n1|n4) KIND=ps ;; *) KIND=ab ;; esac
  python -m eval.experiments.prosody_goal.n_pack "$KIND" "$OUT" --probe "$N_PROBE" --lang "$N_LANG" --dest "$PACKS/n_${N_PROBE}_${N_LANG}" --key "$PACKS/key_n_${N_PROBE}_${N_LANG}.json" \
    ${VOICES_ROOT:+--voices-root "$VOICES_ROOT"}
  ls -l "$PACKS/n_${N_PROBE}_${N_LANG}" "$PACKS/key_n_${N_PROBE}_${N_LANG}.json"
  echo "done mode=$MODE run=$RUN $(date -Is)"
  exit 0
fi

if [ "$MODE" = speaker ]; then
  OUT=$RUN_DIR/out
  [ -d "$OUT/wav" ] || { echo "no finished run at $OUT"; exit 2; }
  PART2PY=${PART2PY:-$R/t1_omnivoice_lora/.venv-omni/bin/python}              # ECAPA runs in Part 2's environment, as the study's speaker jobs
  [ -x "$PART2PY" ] || { echo "no Part 2 python at $PART2PY"; exit 2; }
  export RESEARCH_MANIFEST="$RUN_DIR/manifest.json"
  SPK=$W/prosody_goal/n/spk_$RUN
  mkdir -p "$SPK"
  "$PART2PY" -m eval.experiments.prosody_research.speaker_check embed --runs "$RUN" --out "$SPK" --enrollment "member_k_pvcmix_${N_LANG}=member_k_zeroshot"
  ls -l "$SPK/speaker.jsonl"
  echo "done mode=$MODE run=$RUN $(date -Is)"
  exit 0
fi

export RESEARCH_MANIFEST="$RUN_DIR/manifest.json" RESEARCH_OUT="$RUN_DIR/out"
if [ "$MODE" = smoke ]; then export N_LIMIT; fi                               # the first N replies: another digest, another run folder
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -m eval.experiments.prosody_research.design "$TABLE"                # the table's size and digests, in the log
python -m eval.experiments.prosody_goal.design_goal size --table "$TABLE"  # calls per arm and the GPU-time estimate
python -m eval.experiments.prosody_research.job --design "$TABLE" --out "$RUN_DIR/out" ${STAGES:+--stages "$STAGES"}
echo "done mode=$MODE run=$RUN $(date -Is)"
