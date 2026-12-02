"""Separately test the pre-precision renderer on all 50 fresh INR sentences."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_reader_report import bind, locate_output, money_forms, surface
from .tamil_repair_result import OLD, replay
from .tamil_role_1000_packet import GOLD, MONEY_NATIVE_SCALE, SOURCE
from .tamil_role_1000_report import RUN


def run(root):
    camp=root/"outputs/retrieval_research";diag=camp/"diagnostics";wt=camp/"worktrees"
    data=diag/"tamil_role_1000_v1";out=diag/"tamil_role_1000_results_v1"
    if sha(data/"sentences.jsonl")!=GOLD:raise ValueError("frozen targets differ")
    raw,base,gpu=bind(camp/"runs"/RUN,data/"sources.jsonl",SOURCE)
    selected=[r for r in read(data/"sentences.jsonl") if r["section"]=="money"]
    jobs=[{"id": r["id"],"raw": r["text"],"labels": base[r["id"]]["word_labels"]} for r in selected]
    after=replay(wt/"tamil_roles1000",gpu["git_sha"],jobs)
    if any(after[i]["plain"]!=base[i]["plain"] or after[i]["error"] for i in after) or len(after)!=50:
        raise ValueError("current renderer did not reproduce all 50 raw GPU results exactly")
    before=replay(wt/"tamil_practical_trace",OLD,jobs)
    rows=[];counts=defaultdict(Counter)
    for r in selected:
        i=r["id"];t,=r["targets"];s=raw[i];a,b=t["bounds"];post=base[i];pre=before[i]
        scope="precision" if len(t["mantissa"].split(".")[1])>2 else "regular"
        target=Decimal(t["mantissa"]);factor=10_000_000 if t["scale"]=="crore" else 100_000
        def forms(v):
            return money_forms(str(v),MONEY_NATIVE_SCALE[t["scale"]],int(v*factor),1)  # noqa: B023 - closure left as written (frozen study)
        truth=forms(target)
        rounded={v for m in (ROUND_CEILING,ROUND_FLOOR) if (v:=target.quantize(Decimal(".01"),rounding=m))!=target}
        def check(spoken):
            if spoken is None:return "unverified",None
            if surface(spoken) in truth:return "proved",str(target*factor)  # noqa: B023 - closure left as written (frozen study)
            for v in sorted(rounded):  # noqa: B023 - closure left as written (frozen study)
                if surface(spoken) in forms(v):return "wrong_value",str(v*factor)  # noqa: B023 - closure left as written (frozen study)
            return "unverified",None
        # There is exactly one annotated fact and the remaining Tamil words
        # contain no other numeral. Anchor by the source offsets in the current
        # trace; remove the *same* surrounding full text from the historical output.
        current=locate_output(s,post,[a,b])
        previous=None
        if not pre["error"] and current and post["plain"].count(current)==1:
            left,right=post["plain"].split(current)
            if left and right and pre["plain"].startswith(left) and pre["plain"].endswith(right):
                previous=pre["plain"][len(left):-len(right)]
        old_status,old_value=("error",None) if pre["error"] else check(previous)
        new_status,new_value=check(current)
        for key in ("all",scope):
            counts[key]["n"]+=1;counts[key]["before:"+old_status]+=1;counts[key]["after:"+new_status]+=1
        rows.append({"id": i,"raw": s,"target_inr": t["numerator"],"input": t["written"],"before": pre["plain"],"before_error": pre["error"],
                         "before_status": old_status,"before_decoded_inr": old_value,"after": post["plain"],"after_status": new_status,
                         "after_decoded_inr": new_value})
    write(out/"money_history.jsonl",rows)
    result={"n": 50,"counts": {k:dict(v) for k,v in counts.items()},"practical_job": gpu["job_id"],"old_renderer": OLD,
                "new_renderer": gpu["git_sha"],"current_renderer_exact_replay": 50,"prior_checkpoint_reinferred": False,
                "predictions_sha": gpu["predictions_sha256"],"rows_sha": sha(out/"money_history.jsonl")}
    write_json(out/"money_history.json",result);return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",required=True,type=Path)
    print(run(p.parse_args().root.resolve())["counts"])
