#!/bin/bash
# short_sense_pair phase 3 (README.md "Phase 3"): every config x runs 1-3, one standard-queue job each.
# Run on the cluster login node from the synced repo root ($W/rime_ssp):  bash frontend/experiments/short_sense_pair/sweep3.sh [CONFIG...]
# Run dirs: $W/short_sense_pair/runs/p3_<config>${TAG}_r<k>; copied back to outputs/short_sense_pair_p3/ under the same name.
# TAG=_w EXTRA=SAVE=1: the same runs again with their weights written (README "Added 1 Dec ~06:35").
# Phase 4b (README "Phase 4"): PREFIX=p4 EXTRA=SAVE=1 bash .../sweep3.sh kd (then kdX, WALL=00:45:00): run dirs p4_<config>_r<k>.
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
jobstatus() { "${STATUS_CMD:?set STATUS_CMD to the batch system command}" "$@"; }
set -eo pipefail
source ./cluster.env
S=$W/short_sense_pair/runs
declare -A CFG=(
  [pairM]=ARCH=pair,MARK=1
  [gloss]=ARCH=gloss,MARK=1
  [span]=ARCH=span,MARK=1
  [spanC]=ARCH=span,POOL=span+cls,MARK=1
  [spanX]=ARCH=span,POOL=cls,MARK=1
  [spanH]=ARCH=span,MARK=1,HEAD_LR=1e-3
  [ctx]=ARCH=span,MASKF=1
  [pairT]=ARCH=pair,TAGGER=1
  [spanT]=ARCH=span,MARK=1,TAGGER=1
  # tuning the two leaders (ctx = form masked, pairM), added 1 Dec ~04:30 after the first sweep
  [ctxM]=ARCH=span,MASKF=1,MARK=1
  [ctxL3]=ARCH=span,MASKF=1,LR=3e-5
  [ctxL1]=ARCH=span,MASKF=1,LR=1e-5
  [ctxE6]=ARCH=span,MASKF=1,EPOCHS=6
  [ctxEMA]=ARCH=span,MASKF=1,EMA=0.999
  [pairML3]=ARCH=pair,MARK=1,LR=3e-5
  [pairME6]=ARCH=pair,MARK=1,EPOCHS=6
  [pairMEMA]=ARCH=pair,MARK=1,EMA=0.999
  # the Gemma data (phase 2's G set) under the leaders
  [ctxHG]=ARCH=span,MASKF=1,GEMMA=1
  [pairMHG]=ARCH=pair,MARK=1,GEMMA=1
  # second round (~04:30): EMA and lr 1e-5 each helped ctx; both, a slower EMA, and with the Gemma set
  [ctxL1EMA]=ARCH=span,MASKF=1,LR=1e-5,EMA=0.999
  [ctxEMA5]=ARCH=span,MASKF=1,EMA=0.9995
  [ctxEMAHG]=ARCH=span,MASKF=1,EMA=0.999,GEMMA=1
  [ctxL1HG]=ARCH=span,MASKF=1,LR=1e-5,GEMMA=1
  [pairML1]=ARCH=pair,MARK=1,LR=1e-5
  # distillation from Gemma 4 31B's soft labels on the train rows (README "Added 1 Dec ~05:00"); KD = the teacher's weight
  [ctxEMAT]=ARCH=span,MASKF=1,EMA=0.999,KD=0.5
  [ctxEMATHG]=ARCH=span,MASKF=1,EMA=0.999,KD=0.5,GEMMA=1
  [ctxEMAT1HG]=ARCH=span,MASKF=1,EMA=0.999,KD=1,GEMMA=1
  [ctxTHG]=ARCH=span,MASKF=1,KD=0.5,GEMMA=1
  [pairMT]=ARCH=pair,MARK=1,KD=0.5
  [pairMTHG]=ARCH=pair,MARK=1,KD=0.5,GEMMA=1
  [pairMT1HG]=ARCH=pair,MARK=1,KD=1,GEMMA=1
  # distillation, second round (README "Added 1 Dec ~05:45"): around ctxEMAT1HG
  [ctxEMArHG]=ARCH=span,MASKF=1,EMA=0.999,GEMMA=T
  [ctxL1T1HG]=ARCH=span,MASKF=1,LR=1e-5,KD=1,GEMMA=1
  [ctxEMA5T1HG]=ARCH=span,MASKF=1,EMA=0.9995,KD=1,GEMMA=1
  [spanEMAT1HG]=ARCH=span,MARK=1,EMA=0.999,KD=1,GEMMA=1
  [pairMEMAT1HG]=ARCH=pair,MARK=1,EMA=0.999,KD=1,GEMMA=1
  # third round (README "Added 1 Dec ~06:15"): around ctxEMArHG (the teacher's hard labels)
  [ctxEMA5rHG]=ARCH=span,MASKF=1,EMA=0.9995,GEMMA=T
  [ctxEMArT5HG]=ARCH=span,MASKF=1,EMA=0.999,KD=0.5,GEMMA=T
  # phase 4b (README "Phase 4"): one span scorer distilled from B (chooser.py teacher), on B's span data, and with the transfer set
  [kd]=ARCH=span,MASKF=1,EMA=0.999,GEMMA=T,KD=0.7,KD_TEMP=2,TEACHER=$W/short_sense_pair/teacherB/scores_train.jsonl
  [kdX]=ARCH=span,MASKF=1,EMA=0.999,GEMMA=T,KD=0.7,KD_TEMP=2,TEACHER=$W/short_sense_pair/teacherB/scores_train_x.jsonl,XFER=$W/short_sense_pair/data/gemma_x.jsonl
)
# phase 2's declared arms (its recipe: pair, no marking; SAVE=1 as H): run dirs p2_<arm>_r<k>
declare -A P2=([G]=GEMMA=only [HG]=GEMMA=1 [HG_ema]=GEMMA=1,EMA=0.999)
if [ "$1" = p2 ]; then
  shift
  for arm in ${@:-G HG HG_ema}; do
    for k in ${RUNS:-1 2 3}; do
      while [ "$(jobstatus -u "$USER" 2>/dev/null | awk '$10 == "Q"' | wc -l)" -ge 9 ]; do sleep 30; done
      until submit -l walltime=00:40:00 -N "ssp_p2$arm" -v "MODE=finetune,SAVE=1,RUN=$k,OUT=$S/p2_${arm}_r$k,${P2[$arm]}" \
        frontend/experiments/short_sense_pair/job.sh; do sleep 30; done
    done
  done
  exit 0
fi
# the LLM chooser fine-tuned (llm_ft.py through llm.sh FT=1): run dirs p3_<name>_r<k>
declare -A LLM=([llmft]=GEMMA= [llmftHG]=GEMMA=1 [llmftTHG]=GEMMA=T)
if [ "$1" = llm ]; then
  shift
  for name in ${@:-llmft llmftHG}; do
    for k in ${RUNS:-1 2 3}; do
      while [ "$(jobstatus -u "$USER" 2>/dev/null | awk '$10 == "Q"' | wc -l)" -ge 9 ]; do sleep 30; done
      until submit -l walltime=01:00:00 -N "ssp_$name" -v "FT=1,RUN=$k,OUT=$S/p3_${name}${TAG}_r$k,${LLM[$name]}${EXTRA:+,$EXTRA}" \
        frontend/experiments/short_sense_pair/llm.sh; do sleep 30; done
    done
  done
  exit 0
fi
for name in ${@:-pairM gloss span spanC spanX spanH ctx pairT spanT}; do
  [ -n "${CFG[$name]+x}" ] || { echo "!!!! unknown config $name"; exit 1; }
  for k in ${RUNS:-1 2 3}; do
    # the queue takes 10 waiting jobs per user: wait for room (jobstatus only, every 30 s)
    while [ "$(jobstatus -u "$USER" 2>/dev/null | awk '$10 == "Q"' | wc -l)" -ge 9 ]; do sleep 30; done
    # two launchers can race for the last slot: a refused submit waits and tries again
    until submit -l walltime=${WALL:-00:30:00} -N "ssp_$name" -v "MODE=finetune,RUN=$k,OUT=$S/${PREFIX:-p3}_${name}${TAG}_r$k,${CFG[$name]}${EXTRA:+,$EXTRA}" \
      frontend/experiments/short_sense_pair/job.sh; do sleep 30; done
  done
done
