#!/bin/bash
# CPU, seconds: the unit tests (tests/test_core.py), from the repository root. P1_ENV_SETUP as for the stages.
#   bash tests/job_tests.sh        (from the repository root)
cd "$(dirname "$0")/.." || exit 1
if [ -n "${P1_ENV_SETUP:-}" ]; then set +u; source "$P1_ENV_SETUP"; fi
python -u -m tests.test_core
rc=$?; echo "exit $rc $(date)"; exit $rc
