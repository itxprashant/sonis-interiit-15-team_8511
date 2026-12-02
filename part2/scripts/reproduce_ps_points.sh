#!/usr/bin/env bash
# ONE command for the Part 2 headline: PS Part 2 points with PS Appendix A 95 % CIs on the released items.
# It runs, in order (each step is also documented in README "Output lock" and "PS points on the locked outputs"):
#   prepare_inputs -> run_inference (final) -> run_baseline (zero-shot) -> check_outputs (both)
#   -> ps_score items -> ps_score measure -> ps_score aggregate
# Run it from the repository root (the folder that holds part1/ ... part4/), on a machine with one GPU, after setup:
#
#   bash part2/scripts/reproduce_ps_points.sh --inputs <released>/part2 --answers <released>/part2 \
#        --seed <released seed> --own-team <our team id> [--team-id T] [--parts N]
#
# --team-id T: --inputs is ONE team's set (e.g. the mid-term test-set layout <dir>/inputs/ + <dir>/answers/).
# --parts N  : run the generation and measurement in N sequential slices (default 1; the result is the same).
# Writes outputs/part2/{final,zero_shot}/ (the locked outputs) and scratch/part2/ (items, manifests, ps/REPORT.md,
# ps/points.csv). Existing outputs are kept, so a re-run continues; start from an empty P2_WORK_DIR (README "Seeds").
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit "${1:-0}"; }
INPUTS= ANSWERS= SEED= OWN= TEAM= PARTS=1
while [ $# -gt 0 ]; do
  case "$1" in
    --inputs) INPUTS=${2:?}; shift 2 ;;
    --answers) ANSWERS=${2:?}; shift 2 ;;
    --seed) SEED=${2:?}; shift 2 ;;
    --own-team) OWN=${2:?}; shift 2 ;;
    --team-id) TEAM=${2:?}; shift 2 ;;
    --parts) PARTS=${2:?}; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "ERROR: unknown argument $1" >&2; usage 2 ;;
  esac
done
[ -n "$INPUTS" ] && [ -n "$ANSWERS" ] && [ -n "$SEED" ] && [ -n "$OWN" ] || usage 2
S=scratch/part2
mkdir -p "$S/ps" outputs/part2
TEAMARG=(); [ -n "$TEAM" ] && TEAMARG=(--team-id "$TEAM")
bash "$HERE/prepare_inputs.sh" --inputs "$INPUTS" "${TEAMARG[@]}" --own-team "$OWN" \
     --out "$S/items.csv" --report "$S/prepare_report.json"
for J in $(seq 0 $((PARTS - 1))); do
  bash "$HERE/run_inference.sh" --batch "$S/items.csv" --out-dir outputs/part2/final --part "$J" --parts "$PARTS"
  bash "$HERE/run_baseline.sh" --batch "$S/items.csv" --out-dir outputs/part2/zero_shot --part "$J" --parts "$PARTS"
done
for SYS in final zero_shot; do
  bash "$HERE/check_outputs.sh" --batch "$S/items.csv" --out-dir "outputs/part2/$SYS" --manifest "$S/manifest_$SYS.csv"
done
E=(bash "$HERE/run_evaluation.sh" ps_score)
"${E[@]}" items --items "$S/items.csv" --answers "$ANSWERS" --out "$S/ps/items_ps.csv"
for J in $(seq 0 $((PARTS - 1))); do
  "${E[@]}" measure --items "$S/ps/items_ps.csv" --out "$S/ps" \
            --system final=outputs/part2/final --system zero_shot=outputs/part2/zero_shot --part "$J" --parts "$PARTS"
done
"${E[@]}" aggregate --items "$S/ps/items_ps.csv" --out "$S/ps" --seed "$SEED"
echo "Part 2 headline: $S/ps/REPORT.md (points: $S/ps/points.csv)"
