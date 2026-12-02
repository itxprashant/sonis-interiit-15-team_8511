#!/bin/bash
# CPU: merge the shards of one stage into its table. STAGE = audio | asr | lid | byt5 | draw | manifest | report |
#   romanize_prepare | romanize_targets | romanize_final | package | corpus_stats.
#   PLANG=Maithili STAGE=asr bash scripts/merge.sh            (CPU: 4 CPUs, 64 GB RAM)
cd "$(dirname "$0")/.." && source scripts/env.sh || exit 1
need PLANG STAGE
for S in $STAGE; do          # STAGE may list several stages, run in order: STAGE="asr lid draw"
case "$S" in
  audio)    python -u -m src.pre_asr.audio    --language "$PLANG" --merge ;;
  asr)      python -u -m src.asr.asr      --language "$PLANG" --merge ;;
  lid)      python -u -m src.post_asr.lid      --language "$PLANG" --merge ;;
  draw)     python -u -m src.post_asr.correction --language "$PLANG" --draw ;;
  byt5)     python -u -m src.post_asr.correction --language "$PLANG" --merge ;;
  report)   python -u -m src.post_asr.report   --language "$PLANG" ;;
  report_noop) echo "audio stage already done" ;;
  manifest) python -u -m src.post_asr.manifest --language "$PLANG" ${CONF:+--conf $CONF} ;;
  romanize_prepare) python -u -m src.post_asr.romanize --language "$PLANG" --prepare ;;
  romanize_targets) python -u -m src.post_asr.romanize --language "$PLANG" --targets ;;
  romanize_final)   python -u -m src.post_asr.romanize --language "$PLANG" --final ;;
  package)          python -u -m src.post_asr.package  --language "$PLANG" ;;
  corpus_stats)     python -u -m tools.corpus_stats --language "$PLANG" ;;
  *) echo "FAIL: unknown STAGE=$S" >&2; exit 2 ;;
esac || { rc=$?; echo "FAIL: merge stage $S exited with $rc" >&2; exit $rc; }
done
echo "exit 0 $(date)"
