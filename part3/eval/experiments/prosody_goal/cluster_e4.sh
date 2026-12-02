#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 00:45:00
# E4 learned judges (README "E4", cap 3 GPU-h) on the E1 defect bench rebuilt on the cluster ($W/prosody_goal/bench_cluster, MODE=build_bench). e4_upload_bench.sh (laptop upload of wavs) is unused: ~20 KB/s.
# One job per MODE:
#   build_bench  CPU only: the E1 bench rebuilt ON the cluster from $CLIPS (clips_cluster.jsonl, made locally by `e4_judges clips`, wav paths already the cluster paths)
#                into $W/prosody_goal/bench_cluster: D1 D2 C D3 D4 + nulls gain_p1 gain_m1 stretch3 (no pyworld / ffmpeg here: D5 D6 N_world N_opus32 are NOT built).
#                NPROC (16) processes share the folder, then one assemble pass writes bench.jsonl.  env: the study's eval env (as cluster_a1.sh).
#   nj       audiobox + indicmos (one pass)      env: the team's nj_extras venv (s3prl, audiobox_aesthetics), no conda  (member_d/metric3 job)
#   utmosv2  UTMOSv2 fold 0, NSHARD procs (CPU-bound spectrograms) env: nj_extras
#   ridge    the team's MMS ridge head (Hindi)   env: conda main + tagger_heads_a100 venv path
#   part4    member_d/judge/judge.py naturalness   env: conda main
#   qwen | gemma   pairwise audio LLMs           env: conda main (transformers 5.16, torch 2.11)
#   wavlm    WavLM-large features + defect head  env: conda main
# Variables (-v): MODE (required), BENCH (default $W/prosody_goal/bench_cluster), CLIPS, NPROC, OUT (default $W/prosody_goal/e4), LIMIT (smoke: first N items), NSHARD (utmosv2, default 8).
#   build   submit -l select=1:ncpus=16:mem=64G -l walltime=00:30:00 -N pgoal_e4_build -v MODE=build_bench eval/experiments/prosody_goal/cluster_e4.sh   (CPU; smoke: -q debug -v MODE=build_bench,LIMIT=8,BENCH=$W/prosody_goal/bench_smoke)
#   smoke   submit -q debug -l walltime=00:30:00 -N pgoal_e4_smoke -v MODE=qwen,LIMIT=20,OUT=$W/prosody_goal/e4_smoke eval/experiments/prosody_goal/cluster_e4.sh
#   full    submit -l walltime=HH:MM:SS -N pgoal_e4_<mode> -v MODE=<mode> eval/experiments/prosody_goal/cluster_e4.sh      (walltime = smoke s/item x items x 1.25)
# Output: $OUT/<metric>.jsonl (declared metrics, for bench_score), $OUT/<judge>.extra.jsonl (extras), pairs ledgers. Resumable: the same command continues.
# Code synced by pgoal_sync.sh to $W/prosody_goal/code. Everything is read-only on the shared tree ($R); nothing is written outside $W.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -euo pipefail
W=${W:-/path/to/workdir/member_a}
R=/path/to/workdir
MODE=${MODE:?MODE=nj|utmosv2|ridge|part4|qwen|gemma|wavlm (submit -v MODE=qwen)}
CODE=${CODE:-$W/prosody_goal/code}
BENCH=${BENCH:-$W/prosody_goal/bench_cluster}
CLIPS=${CLIPS:-$W/prosody_goal/bench_cluster_in/clips_cluster.jsonl}
NPROC=${NPROC:-16}
OUT=${OUT:-$W/prosody_goal/e4}
LIMIT=${LIMIT:-0}
NSHARD=${NSHARD:-8}
mkdir -p "$W/logs" "$OUT"
LOG="$W/logs/pgoal_e4_${MODE}_${JOB_ID:-nojob}.log"
exec > >(tee -a "$LOG") 2>&1
echo "mode=$MODE limit=$LIMIT job=${JOB_ID:-} host=$(hostname) sha=$(cat "$CODE/.synced_sha" 2>/dev/null || echo unknown) $(date -Is)"
if [ -z "${JOB_ID:-}" ]; then echo "this script runs inside a batch job (submit), never on a login node"; exit 2; fi
if [ "$MODE" != build_bench ]; then [ -f "$BENCH/bench.jsonl" ] || { echo "no bench at $BENCH (run MODE=build_bench first)"; exit 2; }; fi

set +u                                                                       # the module / conda scripts read unset variables
source /etc/profile.d/modules.sh
module load cuda/13.0
case "$MODE" in
  build_bench) PY=$R/member_b/envs/eval/bin/python ;;                            # the study's env (numpy, soundfile, scipy); no GPU needed
  nj|utmosv2) PY=$R/naturalness_judge/cache/envs/nj_extras/bin/python ;;    # as member_d/metric3/job_probe_external.sh: no conda
  ridge|part4|qwen|gemma|wavlm)
    source /path/to/anaconda3/etc/profile.d/conda.sh
    conda activate /path/to/anaconda3/envs/main
    PY=python ;;
  *) echo "unknown MODE $MODE"; exit 2 ;;
esac
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$CODE" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_CACHE_DIR="${TMPDIR:-/tmp}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
cd "$CODE"
[ "$MODE" = build_bench ] || $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
RUN="$PY -m eval.experiments.prosody_goal.e4_judges"

case "$MODE" in
  build_bench)
            [ -f "$CLIPS" ] || { echo "no clips at $CLIPS (upload outputs/prosody_goal/bench/clips_cluster.jsonl)"; exit 2; }
            mkdir -p "$BENCH"
            BB="$PY -m eval.experiments.prosody_goal.bench_build build $CLIPS $BENCH --families D1,D2,D3,D4,C,N --nulls N_gain_p1,N_gain_m1,N_stretch3"
            [ "$LIMIT" != 0 ] && BB="$BB --limit $LIMIT"
            pids=(); for i in $(seq 0 $((NPROC-1))); do $BB --part "$i/$NPROC" & pids+=($!); done
            rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
            [ $rc = 0 ] || { echo "a build part failed; rerun the same command (resumable)"; exit 1; }
            $BB                                                                  # assemble bench.jsonl from the shards
            wc -l "$BENCH/bench.jsonl" "$BENCH/skipped.jsonl"
            $RUN plan "$BENCH" ;;
  nj)       $RUN run --judge audiobox,indicmos --bench "$BENCH" --out "$OUT" --limit "$LIMIT" ;;
  utmosv2)  pids=()
            for i in $(seq 0 $((NSHARD-1))); do
              $RUN run --judge utmosv2 --bench "$BENCH" --out "$OUT" --shard "$i/$NSHARD" --limit "$LIMIT" & pids+=($!)
            done
            rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
            $RUN merge --judge utmosv2 --out "$OUT"; exit $rc ;;
  ridge)    $RUN run --judge ridge_head --bench "$BENCH" --out "$OUT" --limit "$LIMIT" ;;
  part4)    $RUN run --judge part4_judge --bench "$BENCH" --out "$OUT" --limit "$LIMIT" ;;
  qwen)     $RUN run --judge qwen --bench "$BENCH" --out "$OUT" --limit "$LIMIT" ;;
  gemma)    $RUN run --judge gemma --bench "$BENCH" --out "$OUT" --limit "$LIMIT" ;;
  wavlm)    $RUN run --judge wavlm_defect_head --bench "$BENCH" --out "$OUT" --limit "$LIMIT" ;;
esac
echo "done $(date -Is)"
