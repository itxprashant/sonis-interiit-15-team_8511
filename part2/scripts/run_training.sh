#!/usr/bin/env bash
# Part 2 training: every stage that produced the trained weights and the donor bank.
#
#   bash scripts/run_training.sh all                          the stages behind the shipped weights, both systems, in order
#   bash scripts/run_training.sh later_rounds                 rounds 3 and 4 of the final system (trained, NOT shipped)
#   bash scripts/run_training.sh STAGE [--system S] [ARGS]    one stage; S = final (default) | voice_gain_baseline
#   bash scripts/run_training.sh list                         the stages, in pipeline order
#
# ARGS: "J NJ" (slice J of NJ) for the sliced stages; a shard K for clean_shard (+ G groups, default 16), clean_asr
# and convert (+ the Seed-VC checkpoint for convert); a config (+ optional resume point) for omnivoice / seedvc.
#   bash scripts/run_training.sh census
#   bash scripts/run_training.sh prompts_export --system voice_gain_baseline 0 4
#   bash scripts/run_training.sh omnivoice src/training/configs/r4_c3_clean.json
# `all` runs the stages in the order, slice counts and configs of the shipped weights (see all_stages below; the copy
# of each run's checkpoint into P2_LARGE_DIR is listed in README.md "Training"); each
# `for` loop there is a set of independent slices that can run in parallel, one per slice.
# Needs P2_DATA_DIR (datasets), P2_MODELS_DIR, P2_SEEDVC_CODE, P2_UTMOS_CODE, P2_PART1_MANIFESTS, P2_HELDOUT_DIR and
# the environment Pythons: P2_PYTHON (main), P2_OMNI_PYTHON (OmniVoice + peft; default P2_PYTHON), P2_SEEDVC_PYTHON
# (Seed-VC), P2_DENOISE_PYTHON (DeepFilterNet). Outputs go to $P2_WORK_DIR/training (default <repo>/work/training).
set -euo pipefail
source "$(dirname "$0")/_common.sh"

SELF="$REPO/scripts/run_training.sh"
OPY=${P2_OMNI_PYTHON:-$PY}
SPY=${P2_SEEDVC_PYTHON:-python}
DPY=${P2_DENOISE_PYTHON:-python3.10}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3} MKL_NUM_THREADS=${MKL_NUM_THREADS:-3} TOKENIZERS_PARALLELISM=false
TRAIN="${P2_WORK_DIR:-$REPO/work}/training"
CONFIGS=src/training/configs

[ $# -eq 0 ] && usage 2
STAGE=$1; shift
SYSTEM=final; REST=()
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage 0 ;;
    --system) SYSTEM=${2:?--system needs final or voice_gain_baseline}; shift 2 ;;
    *) REST+=("$1"); shift ;;
  esac
done
case "$SYSTEM" in final|voice_gain_baseline) ;; *) die "--system must be final or voice_gain_baseline" ;; esac
A1=${REST[0]:-}; A2=${REST[1]:-}
J=${A1:-0}; NJ=${A2:-1}
final_only() { [ "$SYSTEM" = final ] || die "stage $STAGE belongs to the final system only"; }
# a config / checkpoint given relative to the caller's folder, else relative to the repository root
user_file() { if [ -e "$(abspath "$1")" ]; then abspath "$1"; else printf '%s\n' "$1"; fi; }

clean_shard() {   # round-4 cleaning of one shard K (0..239 or p0..p39) in G parallel groups
  local K=${A1:?clean_shard needs a shard K} G=${A2:-16} CLEAN="$TRAIN/final/clean" WORK STUB NG dev g
  [ -f "$CLEAN/done/$K.parquet" ] && { echo "shard $K already done"; exit 0; }
  WORK=$(mktemp -d "${TMPDIR:-/tmp}/clean.XXXXXX"); trap 'rm -rf "$WORK"' EXIT
  "$PY" -m src.training.cleaning.export export "$K" "$WORK" "$G" || exit 1
  IFS=, read -ra GL <<< "${CUDA_VISIBLE_DEVICES:-}"; NG=${#GL[@]}
  STUB="$REPO/src/inference/nogit"   # a `git` that exits 128: DeepFilterNet asks git for its version
  for g in $(seq 0 $((G - 1))); do
    [ -d "$WORK/orig/$g" ] || continue
    dev=""; [ "$NG" -gt 0 ] && dev=${GL[$((g % NG))]}
    CUDA_VISIBLE_DEVICES=$dev PATH="$STUB:$PATH" OMP_NUM_THREADS=4 \
      "$DPY" src/training/cleaning/denoise_dir.py "$WORK/orig/$g" "$WORK/den/$g" > "$WORK/den_$g.log" 2>&1 &
  done; wait
  for g in $(seq 0 $((G - 1))); do
    [ -d "$WORK/den/$g" ] || continue
    OMP_NUM_THREADS=2 "$PY" -m src.training.cleaning.loudness_dir "$WORK/den/$g" "$WORK/orig/$g" "$WORK/loud/$g" \
      > "$WORK/loud_$g.log" 2>&1 &
  done; wait
  "$PY" -m src.training.cleaning.export finish "$K" "$WORK"
}

all_stages() {    # the whole pipeline, every stage in order (each stage in its own process)
  st() { bash "$SELF" "$@"; }
  local C=$CONFIGS S SVC j k
  # 1. hi / ta / en clips (shared)
  st census
  st select_clips
  for j in 0 1; do st retranscribe "$j" 2; done
  st retranscribe_apply
  st alt_text
  st vaani_index
  # 2. Seed-VC stage 1 (shared; released Seed-VC -> 40k steps on the hi/ta/en clips)
  st seedvc "$C/b_ws_r1.yml"
  # 3. hi / ta / en donor candidates + same-person guard (shared)
  st cand_plan
  for j in 0 1 2 3; do st cand_export "$j" 4; done
  st cand_embed
  st cand_guard
  for j in $(seq 0 11); do st score_common "$j" 12; done
  # 4. hi / ta / en target tokens (shared)
  for j in $(seq 0 7); do st tokens_shared "$j" 8; done
  # 5. per system: Bhojpuri data, then its donor bank (shared hi / ta / en speakers + its own Bhojpuri speakers)
  for S in final voice_gain_baseline; do
    st bho --system "$S"
    st bho_plan --system "$S"
    for j in 0 1 2 3; do st bho_export --system "$S" "$j" 4; done
    for j in 0 1 2 3; do st score_bho --system "$S" "$j" 4; done
    st bank_select --system "$S"
  done
  # 6. per system: Seed-VC, prompts, tokens, round-2 pairs
  for S in final voice_gain_baseline; do
    if [ "$S" = final ]; then SVC=b_ws_cbt; else SVC=b_ws_vg; fi
    st seedvc "$C/$SVC.yml"
    st prompts_reals --system "$S"
    for j in 0 1 2 3; do st prompts_export --system "$S" "$j" 4; done
    st prompts_embed --system "$S"
    st prompts_plan --system "$S"
    for k in $(seq 0 39); do st convert --system "$S" "$k" "$TRAIN/$S/runs/$SVC/ema-8000.pth"; done
    st prompts_assemble --system "$S"
    for j in $(seq 0 3); do st tokens_bho --system "$S" "$j" 4; done
    for j in $(seq 0 7); do st tokens_prompt --system "$S" "$j" 8; done
    st pairs --system "$S"
  done
  # 6b. per system: the GOP recogniser its OmniVoice GOP loss uses, trained on its own target tokens (shipped:
  #     <P2_LARGE_DIR>/weights/gop_recognizer and <P2_LARGE_DIR>/weights/voice_gain_baseline/gop_recognizer)
  for S in final voice_gain_baseline; do st gop_recognizer --system "$S"; done
  #     the adapter configs read each recogniser from P2_LARGE_DIR ({LARGE} in a_gop.json / a_vg.json): put the new ones there
  LG="${P2_LARGE_DIR:-$REPO/large}"
  for S in final voice_gain_baseline; do
    D="$LG/weights/gop_recognizer"; [ "$S" = final ] || D="$LG/weights/voice_gain_baseline/gop_recognizer"
    mkdir -p "$D" && cp "$TRAIN/$S/runs/gop_recognizer/model.pt" "$TRAIN/$S/runs/gop_recognizer/vocab.json" "$D/" || exit 1
  done
  # 6c. voice-gain baseline OmniVoice (checkpoint-30000 is the shipped baseline adapter)
  st omnivoice "$C/a_vg.json"
  # 7. final system: base GOP run (checkpoint-30000 is the shipped final adapter)
  st omnivoice "$C/a_gop.json"
  echo "training pipeline finished (the stages of the shipped weights): $TRAIN"
}

later_rounds() {  # rounds 3 and 4 of the final system: trained (round 3 evaluated in experiment 18, round 4 not evaluated here), NOT in the shipped weights
  st() { bash "$SELF" "$@"; }
  local C=$CONFIGS j k
  # 8. round 3: long + conversational targets (continued training from a_gop checkpoint-30000)
  st long_targets
  for j in $(seq 0 15); do st long_tokens "$j" 16; done
  st long_pairs
  st omnivoice "$C/c3_strong_long.json"
  # 9. final system, round 4: clean every training clip, CER filter, retrain both models
  st clean_union
  st clean_prompt_shards
  for k in $(seq 0 239) $(seq 0 39 | sed 's/^/p/'); do st clean_shard "$k"; done
  for k in $(seq 0 239); do st clean_asr "$k"; done
  st clean_map
  st seedvc "$C/b_ws_r4_clean.yml"
  for j in $(seq 0 15); do st clean_tokens_target "$j" 16; done
  for j in $(seq 0 15); do st clean_tokens_long "$j" 16; done
  for j in $(seq 0 7); do st clean_tokens_prompt "$j" 8; done
  st clean_pairs
  st omnivoice "$C/r4_c3_clean.json"
  echo "rounds 3 and 4 finished (not shipped): $TRAIN"
}

LIST="data:   census select_clips retranscribe retranscribe_apply alt_text vaani_index
bank:   cand_plan cand_export cand_embed cand_guard score_common bho_plan bho_export score_bho bank_select
system: bho prompts_reals prompts_export prompts_embed prompts_plan convert prompts_assemble tokens_shared tokens_bho
        tokens_prompt pairs                                         (--system final | voice_gain_baseline)
final:  long_targets long_tokens long_pairs clean_union clean_prompt_shards clean_shard clean_asr clean_map
        clean_tokens_target clean_tokens_long clean_tokens_prompt clean_pairs
models: gop_recognizer omnivoice seedvc
runs:   all (the shipped weights) | later_rounds (rounds 3 and 4, not shipped)"

case "$STAGE" in
  -h|--help) usage 0 ;;
  list) echo "$LIST" ;;
  all) [ "$SYSTEM" = final ] && [ ${#REST[@]} -eq 0 ] || die "'all' takes no arguments (it trains both systems)"
       all_stages ;;
  later_rounds) [ "$SYSTEM" = final ] && [ ${#REST[@]} -eq 0 ] || die "'later_rounds' takes no arguments"
       later_rounds ;;
  # ---- hi / ta / en data (shared by both systems; CPU unless noted)
  census)             "$PY" -m src.training.data.census ;;
  select_clips)       "$PY" -m src.training.data.select_clips ;;
  retranscribe)       "$PY" -m src.training.data.retranscribe --part "$J" --parts "$NJ" ;;     # GPU; resumable
  retranscribe_apply) "$PY" -m src.training.data.retranscribe --apply ;;
  alt_text)           "$PY" -m src.training.data.alt_text ;;
  vaani_index)        "$PY" -m src.training.data.vaani_index ;;
  # ---- donor banks: shared hi / ta / en candidates, then one bank per system (--system)
  cand_plan)    "$PY" -m src.training.bank.candidates plan ;;
  cand_export)  "$PY" -m src.training.bank.candidates export --part "$J" --parts "$NJ" ;;
  cand_embed)   "$OPY" -m src.training.bank.candidates embed ;;                                 # GPU
  cand_guard)   "$PY" -m src.training.bank.candidates guard ;;
  score_common) "$OPY" -m src.training.bank.bank score --set common --part "$J" --parts "$NJ" ;;  # GPU, UTMOSv2
  bho_plan)     "$PY" -m src.training.bank.bank bho_plan --system "$SYSTEM" ;;
  bho_export)   "$PY" -m src.training.bank.bank bho_export --system "$SYSTEM" --part "$J" --parts "$NJ" ;;
  score_bho)    "$OPY" -m src.training.bank.bank score --set bho --system "$SYSTEM" --part "$J" --parts "$NJ" ;;  # GPU
  bank_select)  "$PY" -m src.training.bank.bank select --system "$SYSTEM" ;;
  # ---- per-system data: Bhojpuri manifests, prompts, prompt conversion, tokens, pairs
  bho)              "$PY" -m src.training.data.bho_manifest --system "$SYSTEM" ;;
  prompts_reals)    "$PY" -m src.training.pairs.prompts reals --system "$SYSTEM" ;;
  prompts_export)   "$PY" -m src.training.pairs.prompts export --system "$SYSTEM" --part "$J" --parts "$NJ" ;;
  prompts_embed)    "$OPY" -m src.training.pairs.prompts embed --system "$SYSTEM" ;;                # GPU
  prompts_plan)     "$PY" -m src.training.pairs.prompts plan --system "$SYSTEM" ;;
  prompts_assemble) "$PY" -m src.training.pairs.prompts assemble --system "$SYSTEM" ;;
  convert)          "$SPY" -m src.training.seedvc.convert "$TRAIN/$SYSTEM/prompts/vc_jobs_${A1:?convert needs a shard K (0..39)}.json" \
                      --checkpoint "$(user_file "${A2:?convert needs the Seed-VC ema-8000.pth of this system}")" ;;  # GPU, Seed-VC env
  tokens_shared)    "$OPY" -m src.training.tokens.tokens --role target --scope shared --part "$J" --parts "$NJ" ;;  # GPU
  tokens_bho)       "$OPY" -m src.training.tokens.tokens --role target --system "$SYSTEM" --part "$J" --parts "$NJ" ;;
  tokens_prompt)    "$OPY" -m src.training.tokens.tokens --role prompt --system "$SYSTEM" --part "$J" --parts "$NJ" ;;
  pairs)            "$OPY" -m src.training.pairs.make_pairs --system "$SYSTEM" ;;
  # ---- final system only: round-3 long targets and round-4 cleaning
  long_targets)        final_only; "$PY" -m src.training.data.long_targets ;;
  long_tokens)         final_only; "$OPY" -m src.training.tokens.tokens_long --part "$J" --parts "$NJ" ;;   # GPU
  long_pairs)          final_only; "$OPY" -m src.training.pairs.make_pairs_long --variant conv_long_strong ;;
  clean_union)         final_only; "$PY" -m src.training.cleaning.union ;;
  clean_prompt_shards) final_only; "$PY" -m src.training.cleaning.prompt_shards ;;
  clean_shard)         final_only; clean_shard ;;                     # CPU, or with GPUs for DeepFilterNet
  clean_asr)           final_only; "$PY" -m src.training.cleaning.asr_filter "${A1:?clean_asr needs a shard K}" ;;  # GPU
  clean_map)           final_only; "$PY" -m src.training.cleaning.build_map ;;
  clean_tokens_target) final_only; "$OPY" -m src.training.tokens.tokens --role target --cleaned --part "$J" --parts "$NJ" ;;
  clean_tokens_prompt) final_only; "$OPY" -m src.training.tokens.tokens --role prompt --cleaned --part "$J" --parts "$NJ" ;;
  clean_tokens_long)   final_only; "$OPY" -m src.training.tokens.tokens_long --cleaned --part "$J" --parts "$NJ" ;;
  clean_pairs)         final_only; "$OPY" -m src.training.pairs.make_pairs_long --variant conv_long_strong --cleaned ;;
  # ---- training runs (1 GPU each; resumable: pass the last checkpoint as the second argument)
  gop_recognizer) "$OPY" -m src.training.gop.token_asr train --system "$SYSTEM" ;;                                  # ~75 min
  omnivoice)      "$OPY" -m src.training.omnivoice.train_adapters --config "$(user_file "${A1:?omnivoice needs a config}")" \
                    ${A2:+--resume "$(user_file "$A2")"} ;;
  seedvc)         "$SPY" -m src.training.seedvc.train_seedvc --config "$(user_file "${A1:?seedvc needs a config}")" \
                    ${A2:+--resume "$(user_file "$A2")"} ;;
  *) echo "unknown stage '$STAGE' (bash scripts/run_training.sh list)" >&2; exit 2 ;;
esac
