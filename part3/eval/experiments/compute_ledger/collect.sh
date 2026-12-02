#!/usr/bin/env bash
# Login node, read only: jobstatus -x -f for the listed job ids -> raw/<id>.txt -> jobs.csv. No compute, no submit, no jobcancel.
#   collect.sh                 # ids from job_ids.txt (one per line, # comments ok)
#   collect.sh 12345 12346     # these ids
# Jobs that batch no longer lists keep their old row in jobs.csv. raw/ is not committed (jobstatus -f names the owner).
submit() { "${SUBMIT_CMD:?set SUBMIT_CMD to the batch system command}" "$@"; }
jobstatus() { "${STATUS_CMD:?set STATUS_CMD to the batch system command}" "$@"; }
jobcancel() { "${CANCEL_CMD:?set CANCEL_CMD to the batch system command}" "$@"; }
set -uo pipefail
cd "$(dirname "$0")"
if [ $# -gt 0 ]; then IDS=("$@"); else
  [ -f job_ids.txt ] || { echo "no ids: pass them or fill job_ids.txt" >&2; exit 1; }
  mapfile -t IDS < <(sed 's/#.*//' job_ids.txt | awk 'NF {print $1}')
fi
mkdir -p raw
got=()
for id in "${IDS[@]}"; do
  if jobstatus -x -f "$id" > "raw/$id.txt" 2> "raw/$id.err"; then got+=("raw/$id.txt"); else echo "jobstatus does not know $id (kept from jobs.csv if there)" >&2; rm -f "raw/$id.txt"; fi
  rm -f "raw/$id.err"
done
[ ${#got[@]} -gt 0 ] || { echo "no job read" >&2; exit 1; }
python3 ledger.py jobs "${got[@]}" --csv jobs.csv
[ -f phases.csv ] && python3 ledger.py sum || echo "no phases.csv yet: jobs.csv written" >&2
