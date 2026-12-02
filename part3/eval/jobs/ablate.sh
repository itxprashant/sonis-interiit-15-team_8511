#!/bin/bash
# resources: 16 CPUs, 1 GPU, 128G RAM
# time limit: 04:00:00
# Ablations of the final system on one split: each arm is holy.sh with one switch changed and its own OUT_DIR, run one after
# another on this job's A100 (one job instead of one per arm: the per-user queue cap). Runs the code it was submit'd from.
#   SET, SPLIT     the split (default clean / validation)
#   ARMS           '+'-joined arm names, default all the text arms in the order below
#   PREFIX         folder prefix, default abl_<set>_<split> (a smoke: PREFIX=abl_smoke N_ITEMS=2)
#   BASE_OUT       the run folder of the final system on this split, if one exists: the `final` arm adds its extra rows there
#                  (spans_noplan, rules, baseline, baseline_clean) instead of rerunning spans. Default $W/holy_out/<prefix>_final.
#   SPEAK=1        audio arms: each arm runs only the one system it changes and speaks it (tts, ASR core + flex, Whisper, SV,
#                  score), so it pairs by reply with the final system's audio run (same voice: pass VOICE_DIR; same per-reply seeds).
#                  Adds the arms noplan, gold_v14 and voice_guard (rows of the final folder, or a no-op, at text level).
# Outputs: $W/holy_out/<prefix>_<arm>/ (REPORT.md, rows/). The fallback-off arm is RIME_FALLBACK=off.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
SET=${SET:-clean}; SPLIT=${SPLIT:-validation}; export SET SPLIT
P=${PREFIX:-abl_${SET}_${SPLIT}}                                               # PREFIX: another folder prefix (smokes)
TEXT=items+tag+xlit:decode+xlit:e2e+run:spans:decode+run:spans:e2e
EXTRA=run:spans_noplan:decode+run:spans_noplan:e2e+tag:rules+xlit:e2e:rules+run:rules:e2e+run:baseline:e2e+run:baseline_clean:e2e
declare -A SWITCH=(                                                            # arm -> the one setting it changes (env assignments)
  [final]=""
  [fb_off]="RIME_FALLBACK=off"
  [attrs_off]="RIME_ATTRS=0"
  [short_off]="RIME_PLAIN_SHORT=0"
  [xlit_top1]="RIME_XLIT=top1"
  [xlit_none]="RIME_XLIT=none"
  [sanitize_off]="SANITIZE=0 RIME_SANITIZE=0"
  [gold_v7]="GOLD=v7"
  [noplan]=""                                                                  # SPEAK only: the arm is its system (spans_noplan)
  [gold_v14]="GOLD=v14"                                                        # SPEAK only: the eval set's gold tags, no attributes
  [voice_guard]="VOICE_GUARD=1"                                                # SPEAK only: acts on the text sent to the voice
  [codes_native]="RIME_CODES=native"                                           # codes and phone numbers in the reply's digit words (the default is en, 30 Nov)
  [rules_codes_en]="RIME_CODES=en"                                             # SPEAK only: the rules-only control with codes in English digit words (the shipped reading)
  [sense_off]="RIME_SENSE=0"                                                   # short-form meanings by the rules alone (no L12)
  [sense_l2r]="RIME_SENSE=l2r"                                                 # short-form meanings by MuRIL's masked-LM score (the 1 Dec morning reader)
  [repairs_off]="RIME_SHAPE_REPAIRS=0"                                         # the planner's label repairs D19-D27 off
  [names_table]="RIME_NAMES=table"                                             # names by the 1 Dec table path, not the name reader
)
ORDER=(final sense_off sense_l2r repairs_off names_table fb_off attrs_off short_off xlit_top1 xlit_none sanitize_off gold_v7 codes_native)
SPEAK_ORDER=(fb_off noplan attrs_off short_off xlit_top1 xlit_none sanitize_off voice_guard gold_v14 gold_v7 codes_native)
declare -A SYSTEM=([noplan]=spans_noplan@e2e [gold_v14]=spans@decode [gold_v7]=spans@decode [rules_codes_en]=rules@e2e)   # the system an arm speaks; default spans@e2e
AUDIO_STAGES=tts+asr:core+asr:flex+asr:whisper_v3+sv+score
if [ "${SPEAK:-0}" = 1 ]; then DEFAULT=("${SPEAK_ORDER[@]}"); else DEFAULT=("${ORDER[@]}"); fi
WANT=(${ARMS//+/ }); [ ${#WANT[@]} -gt 0 ] || WANT=("${DEFAULT[@]}")
date; echo "set=$SET split=$SPLIT speak=${SPEAK:-0} arms=${WANT[*]}"
FAILED=()
for arm in "${WANT[@]}"; do
  [ -n "${SWITCH[$arm]+x}" ] || { echo "!!!! unknown arm $arm (${ORDER[*]} / SPEAK=1: ${SPEAK_ORDER[*]})"; FAILED+=("$arm"); continue; }
  if [ "${SPEAK:-0}" = 1 ]; then
    [ "$arm" != final ] || { echo "!!!! final is the headline audio run, not an arm"; FAILED+=("$arm"); continue; }
    sys=${SYSTEM[$arm]:-spans@e2e}; out=$W/holy_out/${P}_$arm
    lvl=${sys#*@}; name=${sys%@*}
    if [ "$lvl" = decode ]; then st=items+tag+xlit:decode+run:$name:decode+$AUDIO_STAGES; else st=items+tag+xlit:e2e+run:$name:e2e+$AUDIO_STAGES; fi
    [ "$name" != rules ] || st=items+tag+tag:rules+xlit:e2e:rules+run:rules:e2e+$AUDIO_STAGES          # the control has its own tags and xlit
    echo "==== arm $arm: ${SWITCH[$arm]:-(no switch)} speaks $sys -> $out $(date +%T)"
    env ${SWITCH[$arm]} AUDIO="$sys" OUT_DIR="$out" STAGES="$st" bash "$CLUSTER_ROOT/eval/jobs/holy.sh" || { echo "!!!! arm $arm FAILED"; FAILED+=("$arm"); }
    continue
  fi
  case $arm in noplan|gold_v14|voice_guard|rules_codes_en) echo "!!!! $arm is an audio arm (SPEAK=1); at text level it is a row of the final folder or a no-op"; FAILED+=("$arm"); continue ;; esac
  if [ "$arm" = final ]; then
    out=${BASE_OUT:-$W/holy_out/${P}_final}
    if [ -f "$out/meta_spans@e2e.json" ]; then st=$EXTRA+score; else st=$TEXT+$EXTRA+score; fi
  else
    out=$W/holy_out/${P}_$arm; st=$TEXT+score
  fi
  echo "==== arm $arm: ${SWITCH[$arm]:-(no switch)} -> $out $(date +%T)"
  env ${SWITCH[$arm]} OUT_DIR="$out" STAGES="$st" bash "$CLUSTER_ROOT/eval/jobs/holy.sh" || { echo "!!!! arm $arm FAILED"; FAILED+=("$arm"); }
done
echo "failed arms: ${FAILED[*]:-none}"; date
