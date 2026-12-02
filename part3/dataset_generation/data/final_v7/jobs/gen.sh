#!/bin/bash
# resources: 16 CPUs, 1 GPU, 96G RAM
# time limit: 06:00:00
# Final tagger run, generated replies (docs/plans/final_tagger_run.md §5.2-5.4): serve Gemma 4 31B (fp8, one A100) and run
# dataset_generation/data/final_v7/write.py steps in STEPS ('+'-joined): write (N briefs x 5 -> $G/gen_raw.jsonl) + rows (plan check,
# LID, contamination, dedup, skeleton cap -> gen_rows.jsonl) + judge (naturalness 1-5 -> gen_judged.jsonl) + keep (>= 4 -> $D/gen.jsonl,
# the label job's input: submit -v MODEL=gemma|qwen,TASKS=gen:tag+value label.sh). write and judge are resumable (re-send on timeout).
# Balance (28 Nov): topupR writes briefs for the (cell, pair, script) groups short of the base mix -> $G/topup_rR.jsonl, writeR writes
# them into the same gen_raw.jsonl (new brief ids), then rows re-gates all raw and judge scores only the new rows. keep caps each
# pair's romanised rows at the base share. Default: two top-up rounds.
# Endterm cells (cells.NEW_CELLS: count_vs_id, mixed_fraction, dot_clock, and_between, bhojpuri, proper_nouns): CELLS=new (all six) or
# CELLS=a+b ('+'-joined; a comma would split submit -v). Then N counts briefs of THOSE cells only (default 6500 -> about 13,000 kept rows;
# weights are kept-row targets), work and output go to $W/final_v7/gen_new and the label job's input is $D/gen.jsonl with
# D=$W/final_v7/data_new (the v7 data/ and gen.jsonl are untouched). proper_nouns reads the gazetteer: GAZETTEER_DIR (default
# outputs/gazetteer under the code dir; sync it first, else only persons from names.tsv are written).
#   smoke: submit -q debug -l walltime=00:30:00 -v N=20,OUTTAG=smoke dataset_generation/data/final_v7/jobs/gen.sh
#   full:  submit -v N=8000 dataset_generation/data/final_v7/jobs/gen.sh
#   new:   submit -v CELLS=new dataset_generation/data/final_v7/jobs/gen.sh                       (smoke: -q debug -l walltime=00:30:00 -v CELLS=new,N=30,OUTTAG=smoke)
# C2 cells (cells.C2_CELLS: products_models, unicode_math, homographs, bhojpuri, proper_nouns at 4k / 3k / 4k / 10k / 4k kept rows): CELLS=c2 (all
# five) or CELLS=c2:a+b. N defaults to 12500 briefs (about 25,000 kept rows); work dir $W/final_v7/gen_c2, output $W/final_v7/data_c2in/gen.jsonl (the
# label job's input with DATA_SFX=_c2in; data_c2 is assemble_c2.sh' output and is never written here). A timed-out job is simply re-sent (write and
# judge resume). c2 smoke: submit -q debug -l walltime=00:30:00 -v CELLS=c2,N=40,OUTTAG=smoke dataset_generation/data/final_v7/jobs/gen.sh
# C3 cells (cells.C3_CELLS: hrs_clock 3k, slash_date 2k kept rows; 1 Dec): CELLS=c3, N defaults to 2500 briefs, work dir $W/final_v7/gen_c3, output
# $W/final_v7/data_c3in/gen.jsonl (label with DATA_SFX=_c3in OUTTAG=c3 PROMPT=v7c TASKS=gen:tag+value, then reconcile_new.sh SFX=c3).
# Site values (W, VLLM_ENV, TORCH_PY, GEMMA_SNAP, QWEN) come from cluster.env; submit from the repo root (docs/cluster/cluster.md).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
case "${CELLS:-}" in c2|c2:*) GS=_c2; DS=_c2in; NDEF=12500 ;; c3|c3:*) GS=_c3; DS=_c3in; NDEF=2500 ;; c4|c4:*) GS=_c4; DS=_c4in; NDEF=5000 ;; c5|c5:*) GS=_c5; DS=_c5in; NDEF=3300 ;; ?*) GS=_new; DS=_new; NDEF=6500 ;; *) GS=""; DS=""; NDEF=8000 ;; esac
D=${D:-$W/final_v7/data$DS}; L=$W/final_v7/logs
CA=""; [ -n "${CELLS:-}" ] && CA="--cells ${CELLS//+/,}"
MODEL=gemma
STEPS=${STEPS:-write+rows+judge+topup1+write1+rows+judge+topup2+write2+rows+judge+keep}; N=${N:-$NDEF}; SEQS=${SEQS:-64}; MAXLEN=${MAXLEN:-16384}
G=$W/final_v7/gen${GS}${OUTTAG:+_$OUTTAG}; O=$G
RIME=${RIME:-$W/rime_v5r}; cd "$RIME" || exit 1
PY=${PY:-$TORCH_PY}   # client: python 3.13 (shared/ needs StrEnum)
case $MODEL in
  gemma) SNAP=$GEMMA_SNAP
         NAME=google/gemma-4-31B-it; MM='{"image":0,"audio":0,"video":0}'; Q="--quantization fp8" ;;
  qwen)  SNAP=$QWEN
         NAME=Qwen/Qwen3.8-27B; MM='{"image":0,"video":0}'; Q="" ;;
  *) echo "unknown MODEL $MODEL"; exit 2 ;;
esac
cache_env; mkdir -p $O $L $D
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$RIME
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
cuda_uuid_to_index                                                         # batch gives UUIDs; vLLM wants indices
date; hostname; nvidia-smi -L; echo "sha $(cat .synced_sha 2>/dev/null) STEPS=$STEPS N=$N CELLS=${CELLS:-} out=$G"
test -f "$SNAP/config.json" || { echo "FAIL: no model at $SNAP"; exit 1; }
PORT=$((19400 + RANDOM % 500)); TAGX=${JOB_ID%%.*}
PATH="$VLLM_ENV/bin:$PATH" "$VLLM_ENV/bin/python" shared/jobs/serve_vllm.py serve "$SNAP" --host 127.0.0.1 --port $PORT \
  --served-model-name $NAME --dtype bfloat16 $Q --gpu-memory-utilization 0.92 --max-model-len $MAXLEN --max-num-seqs $SEQS \
  --enable-prefix-caching --trust-remote-code --limit-mm-per-prompt "$MM" > $L/vllm_${MODEL}_$TAGX.log 2>&1 &
SPID=$!; trap "kill $SPID 2>/dev/null" EXIT
vllm_wait $PORT 150 $SPID || { echo "FAIL: vLLM did not start"; tail -60 $L/vllm_${MODEL}_$TAGX.log; exit 1; }
echo "vLLM up $(date)"
U=http://127.0.0.1:$PORT/v1; WR="$PY -u -m dataset_generation.data.final_v7.write"
for step in ${STEPS//+/ }; do
  echo "==== $step $(date +%T)"
  case $step in
    write) $WR write --n $N $CA --shard ${SHARD:-0/1} --out $G/gen_raw.jsonl --url $U --workers $SEQS || echo "!!!! write FAILED" ;;
    rows)  $WR rows --raw $G/gen_raw.jsonl --out $G/gen_rows.jsonl > $G/rows_report.json || echo "!!!! rows FAILED"; cat $G/rows_report.json ;;
    judge) $WR judge --rows $G/gen_rows.jsonl --out $G/gen_judged.jsonl --url $U --workers $SEQS || echo "!!!! judge FAILED" ;;
    topup[0-9]) R=${step#topup}
           $WR topup --n $N $CA --rows $G/gen_rows.jsonl --judged $G/gen_judged.jsonl --out $G/topup_r$R.jsonl --round $R | tee $G/topup_r${R}_report.json || echo "!!!! $step FAILED" ;;
    write[0-9]) R=${step#write}
           $WR write --n $N --briefs $G/topup_r$R.jsonl --out $G/gen_raw.jsonl --url $U --workers $SEQS || echo "!!!! $step FAILED" ;;
    keep)  if [ -n "${OUTTAG:-}" ]; then K=$G/gen.jsonl; else K=$D/gen.jsonl; fi
           $WR keep --n $N $CA --rows $G/gen_rows.jsonl --judged $G/gen_judged.jsonl --out $K | tee $G/keep_report.json || echo "!!!! keep FAILED" ;;
    *) echo "unknown step $step" ;;
  esac
done
date
