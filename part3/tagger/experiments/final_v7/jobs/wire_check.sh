#!/bin/bash
# resources: 8 CPUs, 1 GPU, 48G RAM
# time limit: 00:30:00
# Wiring check for the runtime default (plan §7.4), validation only: the bench `tag` stage on the final_v7 ckpt (tagger/v7.py, bench env)
# must give the pick-time decode's labels / attrs / attr_p (train.py --load, trainer env), and build_frontend's text must equal the
# scored spans@e2e trace.   submit tagger/experiments/final_v7/jobs/wire_check.sh
# Site values (W, TORCH_PY, MURIL_DIR, XLIT_MODEL_DIR) come from cluster.env; submit from the repo root (docs/cluster/cluster.md).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
RIME=$W/rime_v5r; cd $RIME || exit 1
REF=${REF:-$W/final_v7/val/B_s4_validation}; OUT=$W/final_v7/wire_check; rm -rf $OUT; mkdir -p $OUT $W/cache/tmp
export TAGGER_DIR=$W/final_v7/runs/B_s4/ckpt_30000.pt ENCODER=$MURIL_DIR MLM=$MURIL_DIR XLIT_DIR=$XLIT_MODEL_DIR
cache_env tmp hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=$RIME
export SET=clean SPLIT=validation OUT_DIR=$OUT
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
PY=$TORCH_PY
cp $REF/items.json $OUT/ && $PY -u -m eval.runner.bench tag || exit 1
$PY - $REF $OUT <<'PY'
import json, os, sys
ref, out = (json.load(open(f"{d}/labels_tagger.json")) for d in sys.argv[1:3])
for k in ("labels", "attrs", "attr_p"):
    diff = [i for i in ref[k] if ref[k][i] != out[k].get(i)]
    print(f"{k}: {len(ref[k])} replies, {len(diff)} differ", diff[:3])
from frontend.renderer.pipeline import build_frontend
fe = build_frontend(os.environ["TAGGER_DIR"], os.environ["XLIT_DIR"], mlm=os.environ["MLM"], encoder=os.environ["ENCODER"])
rows = [json.loads(l) for l in open(f"{sys.argv[1]}/trace_spans@e2e.jsonl")]
got = fe.batch([r["input"] for r in rows], [r["pair"] for r in rows])
bad = [(r["id"], r["output"], g) for r, g in zip(rows, got) if r["output"] != g]
print(f"build_frontend text: {len(rows)} replies, {len(bad)} differ from spans@e2e")
for b in bad[:5]: print(" ", b)
PY
