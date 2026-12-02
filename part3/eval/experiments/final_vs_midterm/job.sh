#!/bin/bash
# resources: 16 CPUs, 1 GPU, 128G RAM
# time limit: 05:00:00
# The final system against the mid-term submission (README.md).
#   submit -v MODE=a,RIME=$W/rime_v5r eval/experiments/final_vs_midterm/job.sh   # mid-term data, stored mid-term results
#   submit -v MODE=b,RIME=$W/rime_v5r eval/experiments/final_vs_midterm/job.sh   # new clean test, everything rerun
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
set -o pipefail
W=/path/to/workdir/member_a; R=/path/to/workdir; A=$R/member_b; M=$R/models
RIME=${RIME:-$W/rime_v5r}; MID_RIME=${MID_RIME:-$W/rime_mid}; PY=${PY:-$A/envs/eval/bin/python}; OUT=${OUT:-$W/final_vs_mid}
MODE=${MODE:-a}; N_ITEMS=${N_ITEMS:-0}; SFX=$([ "$N_ITEMS" != "0" ] && echo _smoke)
FINAL_TAGGER=${FINAL_TAGGER:-$W/final_v7/runs/B_s4/ckpt_30000.pt}; MID_TAGGER=$A/rime-train/out/models/v1/models/V2_s1234   # V2: the mid-term pipeline, compared only
export ENCODER=$A/models/muril-base-cased MLM=$A/models/muril-base-cased XLIT_DIR=$A/models/indicxlit
export OMNIVOICE=$M/omnivoice INDIC_CORE=$M/indic-transcribe-core REF_DIR=$RIME/eval/runner/ref_voices
C=$W/cache; mkdir -p $C/tmp $OUT $W/logs
export TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton XDG_CACHE_HOME=$C/xdg TMPDIR=$C/tmp HF_HOME=$C/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 SKIP=wfst
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
module unload cuda/13.0 2>/dev/null || true; module load cuda/12.6 2>/dev/null || true
for d in /usr/local/cuda-12.6/lib64 /apps/cuda/12.6/lib64; do [ -d $d ] && export LD_LIBRARY_PATH=$d:${LD_LIBRARY_PATH:-}; done
date; hostname; echo "final sha $(cat $RIME/.synced_sha 2>/dev/null) mid $(cat $MID_RIME/.mid_sha 2>/dev/null) MODE=$MODE N_ITEMS=$N_ITEMS"
FAILED=()
# bench <code dir> <run dir> <stage args...>   (SET / SPLIT / TAGGER_DIR / AUDIO from the caller's environment)
bench() { local code=$1 d=$2; shift 2; echo "== $(basename $d): $* $(date +%T)"
  (cd $code && PYTHONPATH=$code OUT_DIR=$d $PY -u -m eval.runner.bench "$@") >> $d/log_$(echo $* | tr ' ' _).txt 2>&1 || { echo "!!!! $(basename $d) $* FAILED"; tail -5 $d/log_$(echo $* | tr ' ' _).txt; FAILED+=("$(basename $d) $*"); }; }
subset() {  # smoke: keep the first N_ITEMS replies per pair x slice in <dir>/items.json
  [ "$N_ITEMS" = "0" ] && return
  $PY - $1/items.json $N_ITEMS <<'PY'
import collections, json, sys
p, n = sys.argv[1], int(sys.argv[2]); j = json.load(open(p, encoding="utf-8")); seen, keep = collections.Counter(), []
for it in j["items"]:
    if seen[(it["pair"], it["slice"])] < n: keep.append(it); seen[(it["pair"], it["slice"])] += 1
j["items"], j["n"] = keep, len(keep); json.dump(j, open(p, "w", encoding="utf-8"), ensure_ascii=False); print("smoke items", len(keep))
PY
}
show() { echo "== $1"; grep -A14 "^| system" $1/REPORT.md | head -14; grep -A12 "^## 3" $1/REPORT.md | head -12; }

if [ "$MODE" = "a" ]; then
  # (a) the stored mid-term runs, copied; only the final system is run; one score for every system
  for pair in "clean test v7_rules" "handwritten all v10_hw"; do
    set -- $pair; export SET=$1 SPLIT=$2; SRC=$W/holy_out/$3; S=$OUT/a_${1}_$2$SFX
    if [ ! -f $S/.copied ]; then
      rm -rf $S; mkdir -p $S
      cp $SRC/items.json $SRC/tts.json $SRC/asr_core.json $SRC/trace_*.jsonl $SRC/meta_*.json $S/ && cp -r $SRC/wav $S/
      rm -f $S/trace_regex_fb@* $S/meta_regex_fb@*                       # the fallback adapter (out4_1b_r4) is not compared
      cp $SRC/labels_tagger.json $S/labels_tagger_mid.json; cp $SRC/REPORT.md $S/REPORT_mid.md; touch $S/.copied
    fi
    subset $S
    MIDAUD=regex@e2e+baseline@e2e+oracle+$([ -f $S/trace_rules@e2e.jsonl ] && echo rules@e2e+)regex@decode
    export TAGGER_DIR=$FINAL_TAGGER
    bench $RIME $S tag; bench $RIME $S xlit decode; bench $RIME $S xlit e2e; bench $RIME $S run spans decode; bench $RIME $S run spans e2e
    export AUDIO=spans@e2e+spans@decode+$MIDAUD
    bench $RIME $S tts; bench $RIME $S asr core; bench $RIME $S score; show $S
  done
elif [ "$MODE" = "b" ]; then
  # (b) the current clean test, everything rerun in a fresh folder (no seeded clips, no LLM cache)
  export SET=clean SPLIT=test; S=$OUT/b_clean_test$SFX; MID=$S/midcode; mkdir -p $S $MID
  # 1. final system + sarvam-m baseline (vLLM) through holy.sh's own stages
  RIME=$RIME OUT_DIR=$S N_ITEMS=$N_ITEMS TAGGER_DIR=$FINAL_TAGGER LLM_CACHED=0 \
    STAGES=items+tag+xlit:decode+xlit:e2e+run:spans:decode+run:spans:e2e+run:baseline:e2e bash $RIME/eval/jobs/holy.sh \
    || FAILED+=("holy stages")
  # 2. the mid-term pipeline from the mid-term code on the same items: V2 tagger, regex decode / e2e, rules e2e
  cp $S/items.json $MID/; export TAGGER_DIR=$MID_TAGGER
  for st in tag "xlit decode" "xlit e2e" "run regex decode" "run regex e2e" "run rules e2e"; do bench $MID_RIME $MID $st; done
  cp $MID/trace_regex@*.jsonl $MID/meta_regex@*.json $MID/trace_rules@e2e.jsonl $MID/meta_rules@e2e.json $S/ || FAILED+=("mid copy")
  cp $MID/labels_tagger.json $S/labels_tagger_mid.json
  # 3. audio and score, every system
  export AUDIO=spans@e2e+spans@decode+regex@e2e+baseline@e2e+oracle+rules@e2e+regex@decode
  bench $RIME $S tts; bench $RIME $S asr core; bench $RIME $S score; show $S
fi
echo "failed: ${FAILED[*]:-none}"; date
