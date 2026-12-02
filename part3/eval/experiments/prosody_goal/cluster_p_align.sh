#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 03:30:00
# Track P labels (plan section 6): manifests, then two forced aligners over native speech. Code synced to $W/rime by
# shared/jobs/sync.sh; everything is written under $W/prosody_goal (docs/cluster/cluster.md). Design: P_DESIGN.md beside this file.
#
#   smoke     submit -q debug -l walltime=00:30:00 -N pgoal_p_smoke -v MODE=smoke eval/experiments/prosody_goal/cluster_p_align.sh
#             a small manifest of two sets (read Hindi, restored Tamil), shard 0 of each, LIMIT utterances (default 96);
#             prints the throughput the full run is sized from. SETS=rasa_hi,mucs_hi also unpacks MUCS (7 GB, minutes)
#   manifest  submit -q debug -l walltime=00:30:00 -N pgoal_p_manifest -v MODE=manifest eval/experiments/prosody_goal/cluster_p_align.sh
#             CPU only: unpacks MUCS once, writes every shard list, reserved_speakers.json and summary.json
#   full      submit -l walltime=HH:MM:SS -N pgoal_p_full -v MODE=full[,PART=0/2] eval/experiments/prosody_goal/cluster_p_align.sh
#             every shard not yet done (resumable: rerun the same command). Never builds the manifest: it stops if
#             $OUT/manifest/summary.json is missing (run MODE=manifest once first). PART=i/n splits the shards over n one-GPU jobs.
#             No new shard starts after (job start + the walltime requested - 15 minutes): the walltime is read from jobstatus, or WALL=<seconds>
#             when jobstatus is not available; STOP_AFTER=<seconds from job start> overrides.
#   bench | pack | router   (debug queue, <30 min: ~25x realtime, 450 bench utterances ~ 1 h of audio ~ 3 min plus model load)
#             submit -q debug -l walltime=00:30:00 -N pgoal_p_bench -v MODE=bench eval/experiments/prosody_goal/cluster_p_align.sh
#             builds a manifest of ONLY the reserved speakers of that pool (p_manifest bench|pack|router, from reserved_speakers.json:
#             $OUT/manifest/ if MODE=manifest has run, else the committed copy), aligns it and exports the audio:
#             $OUT/{bench,pack,router}/ (boundaries / utterances jsonl, done.json) and $OUT/{bench,pack,router}/wav/ (24 kHz mono 16-bit);
#             router also writes $OUT/manifest_router/router_prompts.json (a rerun moves the old $OUT/router and $OUT/manifest_router to *_v1_<time> first). Pull the folder, then bench_native.py (local CPU).
#   summary   printed at the end of every mode: per set hours, realtime factor, aligner agreement, bins.
# Variables (-v, comma-separated): MODE, LIMIT, SCALE (multiplies the hours caps), SETS, PART, WALL, STOP_AFTER, WORKERS.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
jobstatus() { "${STATUS_CMD:?set STATUS_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -euo pipefail
W=${W:-/path/to/workdir/member_a}
R=/path/to/workdir                                    # read-only: shared models and data
DATA=${DATA:-$R/data}; MMS=${MMS:-$R/models/mms-1b-all}; WHISPER=${WHISPER:-$R/models/whisper-large-v3}
OUT=${OUT:-$W/prosody_goal/p_align}; CODE=${CODE:-$W/prosody_goal/code}
MODE=${MODE:-smoke}; SETS=${SETS:-}; SETS=${SETS//+/,}                                    # submit -v cannot carry commas: SETS=a+b
T0=$(date +%s)                                                                           # job start, for the time budget
mkdir -p "$W/logs" "$OUT" "$W/cache/tmp"
LOG="$W/logs/pgoal_p_align_${MODE}_${JOB_ID:-nojob}.log"
exec > >(tee -a "$LOG") 2>&1
echo "mode=$MODE job=${JOB_ID:-} host=$(hostname) log=$LOG out=$OUT sha=$(cat "${CODE:-$W/prosody_goal/code}/.synced_sha" 2>/dev/null || echo unknown) $(date -Is)"
if [ -z "${JOB_ID:-}" ]; then echo "this script runs inside a batch job (submit), never on a login node"; exit 2; fi

set +u                                                                         # conda's activate.d scripts read unset variables
source /etc/profile.d/modules.sh; module load cuda/13.0
source /path/to/anaconda3/etc/profile.d/conda.sh
conda activate /path/to/anaconda3/envs/main
source /path/to/workdir/tagger_heads_a100/.venv/bin/activate     # transformers 4.57.6 first on the path
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PGOAL_WORKSPACE=$W/prosody_goal PYTHONPATH=${CODE:-$W/prosody_goal/code} OMP_NUM_THREADS=2 TMPDIR=$W/cache/tmp XDG_CACHE_HOME=$W/cache/xdg HF_HOME=$W/cache/hf
CODE=${CODE:-$W/prosody_goal/code}; cd "$CODE"
python -c "import torch, transformers, pyarrow, soundfile, scipy; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

manifest() {                                                                 # $1 folder, $2.. extra arguments
  local dest=$1; shift
  python -m eval.experiments.prosody_goal.p_manifest build --data "$DATA" --mucs "$OUT/mucs" --out "$dest" "$@"
}
unpack_mucs() {
  mkdir -p "$OUT/mucs"
  for part in train test; do
    if [ ! -f "$OUT/mucs/$part/transcripts/text" ]; then
      echo "unpacking MUCS $part $(date -Is)"
      tar xzf "$DATA/mucs2021/slr104/Hindi-English_$part.tar.gz" -C "$OUT/mucs"
      ls "$OUT/mucs" "$OUT/mucs/$part/transcripts" | head -20
    fi
  done
}
wall_seconds() {                                                                           # the walltime this job asked for
  if [ -n "${WALL:-}" ]; then echo "$WALL"; return; fi
  local w
  w=$(jobstatus -f "$JOB_ID" 2>/dev/null | sed -n 's/^ *Resource_List.walltime = //p' | head -1)
  [ -n "$w" ] || w=${JOB_WALLTIME:-}
  case "$w" in
    *:*:*) IFS=: read -r h m x <<<"$w"; echo $((10#$h * 3600 + 10#$m * 60 + 10#${x%%.*})) ;;
    ''|*[!0-9]*) echo "cannot read the walltime from jobstatus or JOB_WALLTIME: pass WALL=<seconds> (-v)" >&2; return 1 ;;
    *) echo "$w" ;;
  esac
}
align() {                                                                    # $1 manifest folder, $2 output folder, $3.. extra
  local man=$1 dest=$2; shift 2
  python -m eval.experiments.prosody_goal.p_align run --manifest "$man" --out "$dest" --mms "$MMS" --whisper "$WHISPER" \
    --workers "${WORKERS:-12}" ${PART:+--part "$PART"} ${DEADLINE:+--deadline "$DEADLINE"} "$@"
  python -m eval.experiments.prosody_goal.p_align summary "$dest"
}

case "$MODE" in
  smoke)
    case "${SETS:-}" in *mucs*) unpack_mucs ;; esac
    manifest "$OUT/manifest_smoke" --sets "${SETS:-rasa_hi,indicvoices_r_ta}" --scale "${SCALE:-0.05}"
    cat "$OUT/manifest_smoke/summary.json" | head -60
    align "$OUT/manifest_smoke" "$OUT/smoke" --max-shards 2 --limit "${LIMIT:-96}"
    head -c 1500 "$OUT"/smoke/*/shard_0000.boundaries.jsonl; echo
    cat "$OUT"/smoke/*/shard_0000.done.json
    ;;
  manifest)
    unpack_mucs
    manifest "$OUT/manifest" --scale "${SCALE:-1.0}" ${SETS:+--sets "$SETS"}
    cat "$OUT/manifest/summary.json"
    ;;
  full)
    if [ ! -f "$OUT/manifest/summary.json" ]; then
      echo "no $OUT/manifest/summary.json: run MODE=manifest first (a full job and its PART jobs never build the manifest)"; exit 2
    fi
    if [ -n "${STOP_AFTER:-}" ]; then DEADLINE=$((T0 + STOP_AFTER)); else DEADLINE=$((T0 + $(wall_seconds) - 900)); fi
    echo "deadline for starting a shard: $(date -d @"$DEADLINE" -Is) (job start $(date -d @"$T0" -Is))"
    align "$OUT/manifest" "$OUT/labels" ${SETS:+--only "$SETS"} ${LIMIT:+--limit "$LIMIT"}
    ;;
  bench|pack|router)
    RES=$OUT/manifest/reserved_speakers.json; [ -f "$RES" ] || RES=$CODE/eval/experiments/prosody_goal/reserved_speakers.json
    [ "$MODE" != bench ] || unpack_mucs
    if [ "$MODE" = router ]; then                                            # a new selection (A4's relaxed prompt rule): p_align skips a shard with a done.json
      for d in "$OUT/router" "$OUT/manifest_router"; do [ ! -d "$d" ] || mv "$d" "${d}_v1_$(date +%s)"; done
    fi
    python -m eval.experiments.prosody_goal.p_manifest "$MODE" --data "$DATA" --mucs "$OUT/mucs" --out "$OUT/manifest_$MODE" --reserved "$RES"
    align "$OUT/manifest_$MODE" "$OUT/$MODE" --export-wav "$OUT/$MODE/wav"
    ls "$OUT/$MODE/wav" | wc -l
    ;;
  *) echo "unknown MODE=$MODE (smoke | manifest | full | bench | pack | router)"; exit 2 ;;
esac
echo "done mode=$MODE $(date -Is)"
