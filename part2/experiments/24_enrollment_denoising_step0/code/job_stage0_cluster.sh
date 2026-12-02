#!/bin/bash
# (as run; scheduler header removed; 1 GPU unless stated)
# STEP 0 of the final pipeline on the cluster (2026-12-01): DeepFilterNet 3 (deepfilternet 0.5.6, CPU torch 2.0.1) from the
# env ${DFN_ENV}, a Python 3.10 environment (see the final pipeline's requirements for step 0).
# Denoises every *.wav in SRC into OUT (same names, input sample rate, PCM16), full suppression (atten-lim none), exactly
# stage0_denoise_enroll.py. CPU only (~0.07 x real time).   SRC=<enrollment dir> OUT=<output dir> bash job_stage0_cluster.sh
set -uo pipefail
# (the cluster's Python 3.10 module was loaded here)
E=${DFN_ENV}
export PATH=$E/nogit:$PATH OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1      # nogit: stub so df's version lookup does not call git
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
DE=${P2_WORK_DIR}/stage0_denoise
cd $DE && DE=$DE $E/bin/python -u stage0_denoise_enroll.py --src-dir "${SRC:?}" --out "${OUT:?}"
