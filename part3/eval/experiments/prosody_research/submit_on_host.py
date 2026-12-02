"""Submit a study job to one named GPU node, through the shared campaign tool and without changing it.

    python -m eval.experiments.prosody_research.submit_on_host gpuNNN --state outputs/prosody_research/campaign.json \
        submit <run id> --queue standard --walltime HH:MM:SS --phase <phase> -- {python} -m ... --out {out}

Why it exists: on 19 Nov 2026 two submissions of one table landed on the same node (gpuNNN) and both stopped after
a few clips with no CPU time accruing, while the same code ran normally on four other nodes. The campaign tool asks
the scheduler for any node; this wrapper adds ``:host=<node>`` to that one request and nothing else. Snapshot, ledger,
reservation and verification are the tool's own. The node is written into the job's ledger entry.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from frontend.experiments.retrieval_research import campaign

SELECT = "select=1:ncpus=16:ngpus=1:mem=96gb"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2 or not re.fullmatch(r"[a-z]+\d+", argv[0]):
        raise SystemExit(__doc__)
    host, rest = argv[0], argv[1:]
    if "submit" not in rest:
        raise SystemExit("only a submission is pinned")
    plain, hits = campaign.ssh, []

    def pinned(state, remote_command, *args, **kwargs):
        if "submit" in remote_command and SELECT in remote_command:
            remote_command = remote_command.replace(SELECT, f"{SELECT}:host={host}", 1)
            hits.append(host)
        return plain(state, remote_command, *args, **kwargs)

    campaign.ssh = pinned
    try:
        sys.argv = ["campaign.py"] + rest
        campaign.main()
    finally:
        campaign.ssh = plain
    if len(hits) != 1:
        raise SystemExit("the scheduler request was not found: nothing was pinned")
    state_path = Path(rest[rest.index("--state") + 1])
    state = json.loads(state_path.read_text(encoding="utf-8"))
    run_id = rest[rest.index("submit") + 1]
    job = next(j for j in state["jobs"] if j["run_id"] == run_id)
    job["requested_host"] = host
    campaign.write_json(state_path, state)


if __name__ == "__main__":
    main()
