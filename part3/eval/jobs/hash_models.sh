#!/bin/bash
# resources: 8 CPUs, 32G RAM
# time limit: 00:30:00
# SHA-256 of every file of every shipped model and of the two LLMs that wrote and labelled the Part 3 training data (PS: freeze
# every LLM that generates Part 3 training data), for freeze.txt. CPU only. Run it from the repo root (submit from there: the log lands there too).
# Writes $W/freeze/{model_hashes.tsv, model_digests.tsv, model_revisions.tsv, parts/<model>.tsv} and the shipped tagger's weights-only export in
# $W/freeze/weights/part3/<TAGGER_NAME>/ (<TAGGER_NAME>.pt, meta.json, SHA256SUMS). Code: eval/release/hash_models.py, tagger/export_weights.py.
#   run:     submit eval/jobs/hash_models.sh          (the debug queue's 30 min may not reach every model: parts are kept, submit again resumes)
#   resume:  submit -q standard -l walltime=01:30:00 eval/jobs/hash_models.sh
# Variables: MODELS (+ list of names to hash, default all; a list without tagger_* entries needs no tagger checkpoint and skips the export), TAGGER_CKPT (default the LoRA adapter, $W/final_v7/runs/tagger_lora_large_r64/ckpt_adapter.pt),
# TAGGER_NAME (default tagger_lora_large: the export's file name and the two rows <name>_ckpt / <name>_export), OUT ($W/freeze),
# MURIL_DIR / XLIT_MODEL_DIR (cluster.env), M (shared models dir, cluster.env), OMNIVOICE_CKPT / SEEDVC_CKPT
# (Part 2's final voice checkpoints: omnivoice and seed-vc are hashed only when these name them; no default). A Hugging Face cache folder is
# hashed as the snapshot refs/main names; model_revisions.tsv records that revision. After the merge, sarvam-m is checked
# against the PS revision's file table (eval/release/revisions/sarvam-m_01534a53.tsv): the job fails if it is not that revision.
# SENSE_LORA (the shipped short-form reader: two LoRA adapters on MuRIL-large, default $W/models/sense_lora_large_2) and SENSE_PAIR (system B,
# opt-in, default $W/short_sense_pair/weights). TAGGER_ENCODER (the tagger's encoder for the export check and the hash, default
# $W/models/encoders/muril-large-cased: the adapter and L12 sit on it; the export's meta.json names google/muril-large-cased).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
: "${JOB_ID:=local}" "${JOB_WORKDIR:=$PWD}"
set -o pipefail
CLUSTER_ROOT=${JOB_WORKDIR:?submit from the repo root}                            # cluster.env and shared/jobs/common.sh live there
source "$CLUSTER_ROOT/cluster.env" && source "$CLUSTER_ROOT/shared/jobs/common.sh" || { echo "!!!! cluster.env or common.sh missing in $CLUSTER_ROOT"; exit 1; }
RIME=${RIME:-$CLUSTER_ROOT}; cd "$RIME" || exit 1                               # the code submit was run from (RIME= another synced copy)
OUT=${OUT:-$W/freeze}; mkdir -p "$OUT/weights/part3"
export PYTHONPATH=$RIME TMPDIR=${TMPDIR:-$W/cache/tmp}; mkdir -p "$TMPDIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
source /etc/profile.d/modules.sh 2>/dev/null || true
date; hostname
echo "sha $(cat .synced_sha 2>/dev/null) OUT=$OUT"
TAGGER_NAME=${TAGGER_NAME:-tagger_lora_large}                                    # the shipped tagger: a LoRA adapter (r64, norms) on the shared MuRIL-large (2 Dec)
TAGGER_ENCODER=${TAGGER_ENCODER:-$W/models/encoders/muril-large-cased}
ORDER=(${TAGGER_NAME}_ckpt ${TAGGER_NAME}_export muril-large-cased muril-large-cased_shipped muril-base-cased indicxlit gemma-4-e4b-it sarvam-m
       whisper-large-v3 wavlm-base-plus-sv omnivoice seed-vc short_sense_lora_large_2 short_sense_lora_large_2_shipped)
OMNIVOICE_CKPT=${OMNIVOICE_CKPT:-}; SEEDVC_CKPT=${SEEDVC_CKPT:-}
WANT=(${MODELS//+/ })
if [ ${#WANT[@]} -eq 0 ]; then                                    # default: every model whose path is known
  for n in "${ORDER[@]}"; do
    [ "$n" = omnivoice ] && [ -z "$OMNIVOICE_CKPT" ] && continue
    [ "$n" = seed-vc ] && [ -z "$SEEDVC_CKPT" ] && continue
    WANT+=("$n")
  done
fi
NEED_TAGGER=0; for n in "${WANT[@]}"; do [[ $n == tagger_* ]] && NEED_TAGGER=1; done

TAGGER_CKPT=${TAGGER_CKPT:-$W/final_v7/runs/tagger_lora_large_r64/ckpt_adapter.pt}
EXP=$OUT/weights/part3/$TAGGER_NAME                                # one folder per tagger: an older export is never hashed with this one
if [ $NEED_TAGGER = 1 ]; then
  test -f "$TAGGER_CKPT" || { echo "!!!! no tagger checkpoint at $TAGGER_CKPT"; exit 1; }
  mkdir -p "$EXP"
  extra=$(ls -A "$EXP" | grep -v -x -E "${TAGGER_NAME}\.pt|meta\.json|SHA256SUMS|tokenizer\.json|tokenizer_config\.json|special_tokens_map\.json|vocab\.txt" || true)
  [ -z "$extra" ] || { echo "!!!! $EXP holds files of another export: $extra"; exit 1; }
  # The export first (torch on CPU): the source checkpoint's folder holds the meta.json V7Tagger reads. --verify loads both and compares.
  if ! test -f "$EXP/${TAGGER_NAME}.pt"; then
    "$TORCH_PY" -m tagger.export_weights "$TAGGER_CKPT" "$EXP" --name "$TAGGER_NAME" --encoder-id google/muril-large-cased --verify "$TAGGER_ENCODER" || { echo "!!!! export failed"; exit 1; }
  fi
  (cd "$EXP" && sha256sum "${TAGGER_NAME}.pt" meta.json $(ls tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt 2>/dev/null) > SHA256SUMS) && cat "$EXP/SHA256SUMS"
else
  echo "tagger skipped: MODELS has no tagger_* entry"
fi
# the short-form reader's shipped copy: the trained folder with the public MuRIL id in place of the training machine's path; its
# manifest base points at the shared ../muril-large-cased
SHIP2=$OUT/weights/part3/sense_lora_large_2
if [[ " ${WANT[*]} " == *" short_sense_lora_large_2_shipped "* ]] && ! test -f "$SHIP2/manifest.json"; then
  "$TORCH_PY" -m eval.release.ship_sense_lora "${SENSE_LORA:-$W/models/sense_lora_large_2}" "$SHIP2" --public google/muril-large-cased \
    --base ../muril-large-cased --verify || { echo "!!!! the two-adapter reader's copy failed"; exit 1; }
fi

# name=path. OmniVoice keeps its audio tokenizer in its own audio_tokenizer/ subfolder (OmniVoice.from_pretrained loads it from there),
# so the omnivoice folder covers both. sarvam-m: the shards, tokenizer files and chat template are all in the folder.
declare -A P=(
  [${TAGGER_NAME}_ckpt]="$TAGGER_CKPT"
  [${TAGGER_NAME}_export]="$EXP"
  [muril-large-cased]="$TAGGER_ENCODER"                           # the shared MuRIL-large as trained on (the cluster copy)
  [muril-large-cased_shipped]="$OUT/weights/part3/muril-large-cased"   # its shipped copy (weights/muril-large-cased; model.safetensors a download)
  [muril-base-cased]="$MURIL_DIR"
  [indicxlit]="$XLIT_MODEL_DIR"
  [gemma-4-e4b-it]="$M/gemma-4-e4b-it"
  [sarvam-m]="$M/sarvam-m"
  [whisper-large-v3]="$M/whisper-large-v3"
  [wavlm-base-plus-sv]="$M/wavlm-base-plus-sv"
  [omnivoice]="$OMNIVOICE_CKPT"                                   # Part 2's final voice (with its audio_tokenizer/ folder)
  [seed-vc]="$SEEDVC_CKPT"                                        # Part 2's final voice conversion
  [short_sense_lora_large_2]="${SENSE_LORA:-$W/models/sense_lora_large_2}"   # the shipped short-form reader as trained: span run 1 + pair run 6 on MuRIL-large
  [short_sense_lora_large_2_shipped]="$SHIP2"                                   # its shipped copy (weights/sense_lora_large_2)
)
SPECS=(); for n in "${WANT[@]}"; do
  [ -n "${P[$n]+x}" ] || { echo "!!!! unknown model $n"; exit 1; }
  [ -n "${P[$n]}" ] || { echo "!!!! $n has no path: set OMNIVOICE_CKPT / SEEDVC_CKPT to Part 2's final checkpoint"; exit 1; }
  SPECS+=("$n=${P[$n]}")
done
"$TORCH_PY" -m eval.release.hash_models hash --out "$OUT" --workers 8 "${SPECS[@]}"
rc=$?
# merge what exists (a model hashed in an earlier run keeps its part)
DONE=(); for n in "${ORDER[@]}"; do [ -f "$OUT/parts/$n.tsv" ] && DONE+=("$n"); done
"$TORCH_PY" -m eval.release.hash_models merge --out "$OUT" "${DONE[@]}"
echo "hashed ${#DONE[@]} of ${#ORDER[@]} models (omnivoice, seed-vc: Part 2's, when their paths are set); rc=$rc; $(date)"
if [ -f "$OUT/parts/sarvam-m.tsv" ]; then                         # the baseline must be the PS revision, file by file
  "$TORCH_PY" -m eval.release.hash_models check --out "$OUT" "sarvam-m=$RIME/eval/release/revisions/sarvam-m_01534a53.tsv" \
    || { echo "!!!! sarvam-m is not the PS revision 01534a53: fix the folder before the freeze"; exit 2; }
fi
# The other pinned revisions (eval/release/revisions/, matched 1 Dec): a mismatch means the cluster copy changed; it warns only.
for c in "muril-base-cased|muril-base-cased_afd9f36c.tsv|--allow-absent --ignore REVISION" "whisper-large-v3|whisper-large-v3_06f233fe.tsv|--allow-absent" \
         "wavlm-base-plus-sv|wavlm-base-plus-sv_feb593a6.tsv|" "gemma-4-e4b-it|gemma-4-e4b-it_3555bddc.tsv|"; do
  IFS='|' read -r n t o <<< "$c"
  [ -f "$OUT/parts/$n.tsv" ] || continue
  "$TORCH_PY" -m eval.release.hash_models check --out "$OUT" "$n=$RIME/eval/release/revisions/$t" $o || echo "!!!! $n differs from its pinned revision $t"
done
MISSING=(); for n in "${WANT[@]}"; do [ -f "$OUT/parts/$n.tsv" ] || MISSING+=("$n"); done
[ ${#MISSING[@]} -eq 0 ] && [ $rc -eq 0 ] || { echo "!!!! incomplete (${MISSING[*]}): submit again (resumes)"; exit 1; }
