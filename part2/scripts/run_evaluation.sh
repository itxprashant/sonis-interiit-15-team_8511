#!/usr/bin/env bash
# Part 2 evaluation: build the evaluation sets, generate, score, report.
#
#   bash scripts/run_evaluation.sh build [ENROLLEES_JSON]               v4 + v4b items (+ test sets if given)    CPU
#   bash scripts/run_evaluation.sh generate SYSTEM [J NJ] [EVALSET]     slice J of NJ of an evaluation set        GPU
#   bash scripts/run_evaluation.sh score    SYSTEM [J NJ] [EVALSET]     PS tools + ECAPA + UTMOSv2 + main ASR    GPU
#   bash scripts/run_evaluation.sh report   [SYSTEMS]                   merge shards -> $P2_RESULTS_DIR/v4b/     CPU
#   bash scripts/run_evaluation.sh testsets [SYSTEM] [J NJ]             test sets end to end for one system: generate
#                                                                       + score each set (REPORT=1: then merge + report)
#   bash scripts/run_evaluation.sh all      [NJ]                        build, then generate + score every system
#                                                                       in NJ slices (sequentially), then report
#   bash scripts/run_evaluation.sh ps_score items|measure|aggregate ARGS   PS Part 2 measures on the RELEASED items:
#       items     --items PREPARED.csv --answers ANSWERS --out ITEMS.csv   output-lock items CSV + released answers
#                 -> ITEMS.csv (item_id = team_id/item_id, lang, text, enrollment, reference, out)           CPU
#       measure   --items ITEMS.csv --out DIR --system final=OUT1 --system zero_shot=OUT2 [--part J --parts NJ]   GPU
#       aggregate --items ITEMS.csv --out DIR [--seed RELEASED_SEED]  ratios to the real recordings, points, CIs   CPU
#       (python -m src.evaluation.part2_score -h; OUT = the --out-dir of run_inference.sh / run_baseline.sh)
#   bash scripts/run_evaluation.sh submitted all OUT_DIR [--earlier NAME=CSV ...]   $P2_RESULTS_DIR/v4b_submitted/ end to end:
#       the v4b items as a batch CSV -> scripts/run_inference.sh --batch for final and voice_gain_baseline into
#       OUT_DIR/<system>/audio (skipped when all 720 WAVs exist) -> link -> score -> report      GPU, then CPU
#   bash scripts/run_evaluation.sh submitted link SYSTEM AUDIO_DIR      v4b audio made by src.inference.cli --batch
#   bash scripts/run_evaluation.sh submitted score SYSTEM [J NJ]        (SYSTEM final | voice_gain_baseline): link it,
#   bash scripts/run_evaluation.sh submitted report --earlier NAME=CSV ..  score it as <SYSTEM>_submitted (a stage whose
#       shard file exists is skipped), then merge + report with earlier per-item scores -> $P2_RESULTS_DIR/v4b_submitted/
#       (python -m src.evaluation.submitted -h; NAME = final_previous)
#   bash scripts/run_evaluation.sh part4 prep   NAME ITEMS.csv [AUDIO_DIR] Part 4 evaluator on the Hindi / Tamil items:
#                                                                       manifests (CPU) + UTMOSv2 for E52 (GPU)
#   bash scripts/run_evaluation.sh part4 score  NAME [J NJ]             every Part 4 measure on slice J of NJ      GPU
#   bash scripts/run_evaluation.sh part4 report SYSTEMS [REFS]          merge slices -> $P2_RESULTS_DIR/part4/<NAME>/per_item.csv,
#                                                                       then $P2_RESULTS_DIR/part4/SUMMARY.md     CPU
#       (python -m src.evaluation.part4_metrics -h: measures, items CSV columns, P2_PART4_* variables)
#   bash scripts/run_evaluation.sh optional items|measure|report ARGS  optional directions ($P2_RESULTS_DIR/optional/):
#       items   --v4b ITEMS_V4B.csv --out DIR                       sentence set + generation / scoring CSVs  CPU
#       measure --items DIR/score_cK.csv --system NAME=OUT --out SCORES --what delivery|conversational
#               (Part 4 tools from P2_PART4_CODE; CER / WavLM-SV: ps_score measure --no-real, same --out)   GPU
#       report  --scores SCORES                                     per-item CSVs, CIs, tables.md           CPU
#       (python -m src.evaluation.optional_claims -h; README.md "Optional directions" has one command per claim)
#
# SYSTEM = final | voice_gain_baseline | zero_shot (the PS Part 2 baseline); EVALSET = v4b (default) | gold |
# handwritten | hard; SYSTEMS = comma list (default final,zero_shot,voice_gain_baseline). Slices of one stage are
# independent: run them in parallel, one per GPU, then the next stage.
# Needs everything inference needs (scripts/run_inference.sh -h) plus the evaluation models (scripts/download.sh),
# P2_UTMOS_CODE, the evaluation inputs (P2_EVAL_* , see README.md) and P2_EVAL_DIR / P2_RESULTS_DIR for the outputs
# (P2_RESULTS_DIR default: <repo>/results; its aggregate tables and RESULTS.md are tracked by git).
set -euo pipefail
source "$(dirname "$0")/_common.sh"

[ $# -eq 0 ] && usage 2
WHAT=$1; shift
check_system() {
  case "${1:-}" in final|voice_gain_baseline|zero_shot) ;;
    *) die "SYSTEM must be final, voice_gain_baseline or zero_shot (got '${1:-}')" ;; esac
}

build() {        # [ENROLLEES_JSON]: v4 (hi/ta/en, 360 items) -> v4b (+ 360 Bhojpuri items) -> test sets
  "$PY" -m src.evaluation.evalset v4
  "$PY" -m src.evaluation.evalset v4b
  if [ $# -ge 1 ]; then "$PY" -m src.evaluation.evalset testsets --enrollees "$(abspath "$1")"; fi
}
generate() {     # SYSTEM [J] [NJ] [EVALSET]
  check_system "${1:-}"
  "$PY" -m src.evaluation.generate --system "$1" --part "${2:-0}" --parts "${3:-1}" --evalset "${4:-v4b}"
}
score() {        # SYSTEM [J] [NJ] [EVALSET]: PS tools (Whisper CER, WavLM-SV) + ECAPA + UTMOSv2, then main ASR
  check_system "${1:-}"
  "$PY" -m src.evaluation.score ps   --system "$1" --part "${2:-0}" --parts "${3:-1}" --evalset "${4:-v4b}"
  "$PY" -m src.evaluation.score main --system "$1" --part "${2:-0}" --parts "${3:-1}" --evalset "${4:-v4b}"
}
report() {       # [SYSTEMS]: merge the score shards of every system, then the reports
  local systems=${1:-final,zero_shot,voice_gain_baseline} s
  for s in ${systems//,/ }; do "$PY" -m src.evaluation.merge --system "$s" --evalset v4b; done
  "$PY" -m src.evaluation.report --systems "$systems"
}
testsets() {     # [SYSTEM] [J] [NJ]: run every slice, then once with REPORT=1
  local s=${1:-final} t
  check_system "$s"
  for t in gold handwritten hard; do
    generate "$s" "${2:-0}" "${3:-1}" "$t"
    score "$s" "${2:-0}" "${3:-1}" "$t"
  done
  if [ "${REPORT:-0}" = 1 ]; then
    for t in gold handwritten hard; do "$PY" -m src.evaluation.merge --system "$s" --evalset "$t"; done
    "$PY" -m src.evaluation.testsets --systems "$s"
  fi
}

optional() {     # items|measure|report ARGS: src.evaluation.optional_claims
  case "${1:-}" in items|measure|report) ;; *) die "optional needs items, measure or report (got '${1:-}')" ;; esac
  "$PY" -m src.evaluation.optional_claims "$@"
}

ps_score() {     # items|measure|aggregate ARGS: src.evaluation.part2_score (PS Part 2 ratios, points, Appendix A CIs)
  case "${1:-}" in items|measure|aggregate) ;; *) die "ps_score needs items, measure or aggregate (got '${1:-}')" ;; esac
  "$PY" -m src.evaluation.part2_score "$@"
}

part4() {        # prep NAME ITEMS [AUDIO_DIR] | score NAME [J NJ] | report SYSTEMS [REFS]: src.evaluation.part4_metrics
  local step=${1:-} s
  case "$step" in
    prep)   [ $# -ge 3 ] || die "part4 prep NAME ITEMS.csv [AUDIO_DIR]"
            "$PY" -m src.evaluation.part4_metrics prep --system "$2" --items "$(abspath "$3")" \
              ${4:+--audio-dir "$(abspath "$4")"}
            "$PY" -m src.evaluation.part4_metrics utmos --system "$2" ;;
    score)  [ $# -ge 2 ] || die "part4 score NAME [J NJ]"
            "$PY" -m src.evaluation.part4_metrics score --system "$2" --part "${3:-0}" --parts "${4:-1}" ;;
    report) [ $# -ge 2 ] || die "part4 report SYSTEMS [REFS]"
            for s in ${2//,/ }; do "$PY" -m src.evaluation.part4_metrics merge --system "$s"; done
            "$PY" -m src.evaluation.part4_metrics report --systems "$2" --refs "${3:-}" \
              ${P2_PART4_LABELS:+--labels "$P2_PART4_LABELS"} ${P2_PART4_HEADLINE:+--headline "$P2_PART4_HEADLINE"} ;;
    *) die "part4 needs prep, score or report (got '$step')" ;;
  esac
}

submitted() {    # all OUT_DIR [ARGS] | link SYSTEM AUDIO_DIR | score SYSTEM [J] [NJ] | report ARGS (src.evaluation.submitted)
  local cmd=${1:-}; shift || true
  case "$cmd" in
    link) "$PY" -m src.evaluation.submitted link --system "${1:?SYSTEM}" --audio-dir "$(abspath "${2:?AUDIO_DIR}")" ;;
    score)
      local s="${1:?SYSTEM}_submitted" j=${2:-0} nj=${3:-1} parts st
      parts=$("$PY" -c "from src.evaluation import settings as S; print(S.EVAL_DIR / 'v4b' / 'parts')")
      for st in ps main; do
        if [ -s "$parts/${st}_${s}_${j}of${nj}.csv" ]; then echo "$st $s $j/$nj: done already"; continue; fi
        "$PY" -m src.evaluation.score "$st" --system "$s" --part "$j" --parts "$nj" --evalset v4b
      done ;;
    report) "$PY" -m src.evaluation.submitted report "$@"; "$PY" -m src.evaluation.submitted check ;;
    check) "$PY" -m src.evaluation.submitted check "$@" ;;
    all)
      local out sys n
      out=$(abspath "${1:?OUT_DIR}"); shift
      [ -f "$out/items_v4b.csv" ] || "$PY" -m src.evaluation.submitted items-csv --out "$out/items_v4b.csv"
      for sys in final voice_gain_baseline zero_shot; do
        n=$(find "$out/$sys/audio" -name '*.wav' 2>/dev/null | wc -l)
        if [ "$n" -lt 720 ]; then
          if [ "$sys" = zero_shot ]; then   # the frozen PS baseline command
            bash scripts/run_baseline.sh --batch "$out/items_v4b.csv" --out-dir "$out/$sys/audio"
          else
            bash scripts/run_inference.sh --batch "$out/items_v4b.csv" --out-dir "$out/$sys/audio" --system "$sys"
          fi
        fi
        submitted link "$sys" "$out/$sys/audio"
        submitted score "$sys" 0 1
      done
      submitted report "$@" ;;
    *) die "submitted needs all, link, score, report or check (got '$cmd')" ;;
  esac
}

case "$WHAT" in
  -h|--help) usage 0 ;;
  part4) need_python "$PY" "main" P2_PYTHON; part4 "$@" ;;
  ps_score) need_python "$PY" "main" P2_PYTHON; ps_score "$@" ;;
  submitted) need_python "$PY" "main" P2_PYTHON; submitted "$@" ;;
  optional) need_python "$PY" "main" P2_PYTHON; optional "$@" ;;
  build|generate|score|report|testsets) need_python "$PY" "main" P2_PYTHON; "$WHAT" "$@" ;;
  all)
    need_python "$PY" "main" P2_PYTHON
    NJ=${1:-1}
    build
    for S in final zero_shot voice_gain_baseline; do
      for J in $(seq 0 $((NJ - 1))); do generate "$S" "$J" "$NJ"; done
      for J in $(seq 0 $((NJ - 1))); do score "$S" "$J" "$NJ"; done
    done
    report ;;
  *) echo "unknown step '$WHAT'" >&2; usage 2 ;;
esac
