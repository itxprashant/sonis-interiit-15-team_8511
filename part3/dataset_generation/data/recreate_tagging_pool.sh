#!/usr/bin/env bash
# Deterministic real-text tagging pool (seed 4): fetch dumps, assemble KEEP_CELLS, 85/5/10 split.
set -euo pipefail
cd "$(dirname "$0")/../.."   # this repository's root from the script's own place (git's top level is the team repository's in its checkout)
PY="${PYTHON:-python}"
"$PY" -m dataset_generation.data.harvest recreate "$@"
