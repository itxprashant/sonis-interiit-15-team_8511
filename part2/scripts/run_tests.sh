#!/usr/bin/env bash
# All unit tests (CPU only, seconds; no model files, no datasets): tests/test_*.py, each run as python -m tests.<name>.
#
#   bash scripts/run_tests.sh [NAME ...]        e.g. bash scripts/run_tests.sh test_include test_inference
#
# Prints each module's result and exits non-zero if any module fails.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

case "${1:-}" in -h|--help) usage 0 ;; esac
need_python "$PY" "main" P2_PYTHON
if [ $# -gt 0 ]; then NAMES=("$@"); else NAMES=(); for t in tests/test_*.py; do NAMES+=("$(basename "$t" .py)"); done; fi
FAILED=()
for n in "${NAMES[@]}"; do
  echo "== tests.$n"
  "$PY" -m "tests.$n" || FAILED+=("$n")
done
if [ ${#FAILED[@]} -gt 0 ]; then echo "FAILED: ${FAILED[*]}"; exit 1; fi
echo "all ${#NAMES[@]} test modules passed"
