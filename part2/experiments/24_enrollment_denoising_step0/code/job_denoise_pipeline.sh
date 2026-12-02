#!/bin/bash
# (as run; scheduler header removed; 1 GPU unless stated)
# One shard of the denoised-enrollment pipeline: the project's final system (donor retrieval -> trained Seed-VC -> final
# OmniVoice + bridge) run on the DENOISED enrollment (stage 0 output, enroll_clean/) and, as the control, on the original
# enrollment; scores speaker similarity and CER for both. Submit via submit_all.sh, or by hand:
#   SHARD=<shard> MAXSEC=4500 bash job_denoise_pipeline.sh   (1 GPU, ~1.5 h walltime)
# (pilot: SHARD=pilot, <= 30 min).  Scratch files live on the compute node and are deleted at the end;
# nothing is written outside <DE>/results/<shard>.csv (appended per row, so a rerun resumes).
set -uo pipefail
DE=${DE:-${P2_WORK_DIR}/denoise_enroll}
W=${W}
P2C=${P2_WORK_DIR}
CONDA_ROOT=${CONDA_ROOT}
CONV=$P2C/runs/b_ws_cbt/ema-8000.pth
CKPT=${CKPT:-$P2C/runs/a_gop/checkpoint-30000}       # override: -v CKPT=<checkpoint dir> (2026-11-30: final = c3_strong_long ckpt-50000)
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load cuda/13.0 2>/dev/null || echo "WARN: cuda module not loaded"
set +u; source $CONDA_ROOT/etc/profile.d/conda.sh; set -u
WORKD=$(mktemp -d "${TMPDIR:-/tmp}/de.XXXXXX")
trap 'rm -rf "$WORKD"' EXIT
export DE W P2C CONV CKPT WORKD SHARD MAXSEC SEED_VC_DIR=$W/third_party/seed-vc
export P2C_ASSETS=$P2C/../part2_cascade/assets P2C_OUTPUTS=$WORKD/outputs
export KEEP_AUDIO=${KEEP_AUDIO:-}                       # set to a folder to keep the generated audio
export TMPDIR=$WORKD HF_HOME=$WORKD/hf ECAPA_SAVEDIR=$WORKD/ecapa
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
mkdir -p "$WORKD/outputs" "$WORKD/conv" "$DE/results"
echo "host $(hostname) job ${JOB_ID:-none} shard $SHARD maxsec ${MAXSEC:-none}"
use_omni() { set +u; type deactivate >/dev/null 2>&1 && deactivate; conda activate "$CONDA_ROOT/envs/main"; source "$W/t1_omnivoice_lora/.venv-omni/bin/activate"; set -u; export PYTHONPATH="$P2C"; }
use_svc()  { set +u; type deactivate >/dev/null 2>&1 && deactivate; conda activate "$CONDA_ROOT/envs/t2parler"; set -u
             export LD_LIBRARY_PATH="$CONDA_ROOT/envs/t2parler/lib/python3.13/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
             export PYTHONPATH="$P2C:$P2C/vendor/pylib"; }
for f in "$CONV" "$CKPT/adapter/adapter_model.safetensors" "$DE/work/shards/$SHARD.json"; do
  [ -r "$f" ] || { echo "FAIL: cannot read $f"; exit 1; }
done
nclean=$(ls "$DE/enroll_clean"/*.wav 2>/dev/null | wc -l)
[ "$nclean" -ge 36 ] || { echo "FAIL: stage 0 has not run (only $nclean files in $DE/enroll_clean); run job_stage0.sh first"; exit 1; }
cd "$P2C"
echo "=== A: donor retrieval";  ( use_omni; python -u "$DE/stage_a.py" ) || { echo "FAIL A"; exit 1; }
echo "=== B: Seed-VC conversion"; ( use_svc; python -u pipeline/seedvc.py jobs "$WORKD/vc_jobs.json" --checkpoint "$CONV" ) 2>&1 | grep -v "it/s\]"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "FAIL B"; exit 1; }
echo "=== C: OmniVoice + scoring"; ( use_omni; python -u "$DE/${STAGE_C:-stage_c.py}" ) || { echo "FAIL C"; exit 1; }
echo "shard $SHARD OK"
