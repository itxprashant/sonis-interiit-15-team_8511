#!/usr/bin/env bash
# Fast-link box: fetch KEEP dumps (seed 4), sample the 110.4k pool, write a compact
# tarball for a slow-internet machine. Does not ship MUCS/CuCom raw dumps.
#
#   dataset_generation/data/pack_tagging_pool.sh
#   dataset_generation/data/pack_tagging_pool.sh --mix              # NLLB Tamil → mixed-tamil-latin first
#   dataset_generation/data/pack_tagging_pool.sh --mix --with-model # also snapshot NLLB into the tar
#
# Unpack on the slow box:
#   tar xzf dataset_generation/data/tagging_pool/rime-tn-carriers.tar.gz -C dataset_generation/data/
set -euo pipefail
cd "$(dirname "$0")/../.."   # this repository's root from the script's own place (git's top level is the team repository's in its checkout)
PY="${PYTHON:-python}"
export PYTHONPATH="${PYTHONPATH:-}:$PWD"
"$PY" -m dataset_generation.data.harvest pack "$@"
