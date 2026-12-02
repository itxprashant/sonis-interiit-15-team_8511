"""Publish the audited contextual Tamil result locally once the fixed cycle completes."""
from __future__ import annotations

import argparse
import fcntl
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_context_card import run as card


def publish(root):
    camp=root/"outputs/retrieval_research";folder=camp/"cycles/tamil_context_probe_v1";d=camp/"diagnostics/tamil_context_actual_v1"
    p=card(root);r=json.loads((d/"report.json").read_text());c=r["actual_counts"];sc=r["source_counts"]
    jobs={j["run_id"]:j for j in json.loads((camp/"campaign.json").read_text())["jobs"]}
    pilot=jobs["tamil_context_probe_pilot_01"];full=jobs["tamil_context_probe_full_01"]
    v=c["fresh"];stems=("embedding","mask","pooled")
    scores=", ".join(f'{k} {v[k+"_posterior"]["all_integer_targets"]}/{v[k+"_agreement"]["all_integer_targets"]}' for k in stems)
    neg=", ".join(f'{k} {sc["stress:unlicensed"][k+"_agreement"].get("unlicensed",0)}' for k in stems)
    nat=", ".join(f'{k} {c["natural"][k+"_agreement"]["changed_vs_money"]}' for k in stems)
    marker="<!-- tamil-context-full:"+full["job_id"]+" -->"
    text=f"""### 2026-11-19 — compare frozen MuRIL representations on new Tamil role words

{marker}

- {pilot["job_id"]}, debug smoke moved to standard when debug had no GPUs, F0 in {pilot["used_seconds"]}/{pilot["requested_seconds"]} s; {full["job_id"]}, standard, F0 in {full["used_seconds"]}/{full["requested_seconds"]} s, same immutable snapshot {full["git_sha"][:7]}. Independent A100 extractions agree within {r["pilot_drift"]:.7g}. All 451 masked contexts bound; no labels or digits in encoder inputs. Three balanced, train-only logistic fits plus matched old controls, no encoder weight updates.
- Full new replies out of 96: practical {v["incumbent"]["all_integer_targets"]}, guarded character {v["char_agree"]["all_integer_targets"]}; posterior / agreement: {scores}. There are 24 independent wording contexts and eight cue heads. On older hard negatives (80, no intervention preferred) the agreement heads committed: {neg}. On all 69 eligible natural replies, complete outputs changed vs money-only: {nat}; this is not an accuracy estimate.
- Full cohort results, matched numeric zero controls and linked proved opposite-role outputs are in [the Tamil context report](research/tamil_contextual_role_probe.md). No extra training sources, natural holdout or listening scores.

"""
    log=root/"docs/LOGBOOK.md"
    with (camp/"cycles/editor_source_v1/logbook.lock").open("a") as h:
        fcntl.flock(h,fcntl.LOCK_EX);old=log.read_text()
        if marker not in old:log.write_text(old.replace("## Entries\n\n","## Entries\n\n"+text,1))
    write_json(folder/"publication.json",{"at": datetime.now(UTC).isoformat(),"report_sha": sha(d/"report.json"),
                "case_map_sha": sha(d/"case_map.json"),"git_doc": str(p.relative_to(root)),"doc_sha": sha(p)})
    return p


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);p.add_argument("--after-cycle",action="store_true")
    a=p.parse_args();root=a.root.resolve();folder=root/"outputs/retrieval_research/cycles/tamil_context_probe_v1"
    while a.after_cycle:
        if (folder/"failure.json").exists():raise SystemExit("feature cycle failure recorded; review before publishing")
        if json.loads((folder/"status.json").read_text())["phase"]=="scored":break
        time.sleep(20)
    print(publish(root))
