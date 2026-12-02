#!/bin/bash
# CPU only. Audio prep for one Part 1 language, parquet shards K::N (prep_lang.py): prepared WAV + amplitude step +
# active-speech seconds, the 490 h pipeline's own functions. Resumable per parquet shard.
# Run:     smoke:  MODE=smoke bash job_prep.sh > logs/prep_smoke.log 2>&1
#          full:   MODE=full PLANG=Magahi K=0 N=2 bash job_prep.sh > logs/prep_Magahi_0.log 2>&1
# Needs: data/vaani/audio/<LANG> (pinned rev 9e6ed4f9), vaani_490h/src_pipeline_final.
set -uo pipefail
cd <work>/other_langs
set +u; source <python_env>; conda activate <python_env>; set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NCPUS=8
echo "host $(hostname) mode ${MODE:?} $(date)"
if [ "$MODE" = smoke ]; then
  python -u prep_lang.py --verify-bhojpuri 300 --out _verify_bhojpuri || exit 1
  python -u prep_lang.py --lang Magahi --out Magahi --k 0 --n 38 --procs 1
else
  python -u prep_lang.py --lang "${PLANG:?}" --out "$PLANG" --k "${K:?}" --n "${N:?}"
fi
echo "exit $? $(date)"
