#!/usr/bin/env bash
# Released inputs -> the items CSV of the Part 1 voice test (CPU, seconds): PS Appendix A part1_sentences (30 pooled
# held-out Bhojpuri sentences) and part1_speaker (1 pooled Part 2 speaker of a team outside Bhojpuri) with the released
# seed. Generate it with run_inference.sh --batch ... --system final and --system voice_gain_baseline.
#
#   bash scripts/prepare_part1_voice.sh --sentences DIR_OR_CSV --speakers DIR --seed SEED --out items.csv
#        [--own-team TEAM] [--part1-teams T1,T2] [--sentences-team T] [--speakers-team T] [--report report.json]
#        [--col ROLE=COLUMN ...] [--drop KEY1,KEY2  (sentences the listeners rejected: the next in hash order replace them)]
#
# See python -m src.inference.prepare_part1_voice -h.
set -euo pipefail
source "$(dirname "$0")/_common.sh"
case "${1:-}" in ""|-h|--help) usage 0 ;; esac
need_python "$PY" "main" P2_PYTHON
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --sentences|--speakers|--out|--report) ARGS+=("$1" "$(abspath "${2:?$1 needs a path}")"); shift 2 ;;
    --seed|--own-team|--part1-teams|--sentences-team|--speakers-team|--col|--drop) ARGS+=("$1" "${2:?$1 needs a value}"); shift 2 ;;
    *) die "unknown argument $1" ;;
  esac
done
exec "$PY" -m src.inference.prepare_part1_voice "${ARGS[@]}"
