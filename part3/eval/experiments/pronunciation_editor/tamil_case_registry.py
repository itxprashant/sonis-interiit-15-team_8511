"""Record only unique mechanically established opposite-role readings in the campaign registry."""
import fcntl
import json
import re

from frontend.experiments.retrieval_research.campaign import write_json


def register(camp, cases, saved, groups, receipts, *, title, date, role_origin="Authored"):
    with (camp/"cycles/editor_source_v1/logbook.lock").open("a") as l:
        fcntl.flock(l,fcntl.LOCK_EX)
        text=cases.read_text();index=max(map(int,re.findall(r"^\| WC-(\d+) ",text,re.MULTILINE)))
        known={}
        for line in text.splitlines():
            if line.startswith("| WC-"):
                z=[v.strip() for v in line.strip("|").split("|")]
                if len(z)==7:known[tuple(z[3:6])]=z[0]
        additions=[];bindings={}
        for key,events in sorted(groups.items()):
            vals=set(events.values())
            if len(vals)!=1:raise ValueError("conflicting target roles")
            wc=known.get(key)
            if wc is None:
                index+=1;wc="WC-"+str(index);role_name=next(iter(vals))
                which=", ".join(sorted({e.split(":")[1] for e in events}))
                row=(wc,date,"ta",*key,f"{role_origin} {role_name} role read as the other operation by {which}; Got/Want are the target span.")
                if any("|" in s or "\n" in s for s in row):raise ValueError("unexpected table delimiter")
                additions.append("| "+" | ".join(row)+" |")
            for event in events:bindings[event]=wc
        if saved.exists():
            prior=json.loads(saved.read_text())
            if prior["bindings"]!=bindings or additions or any(prior.get(k)!=v for k,v in receipts.items()):raise ValueError("existing case receipt changed")
            return prior
        if additions:
            with cases.open("a",encoding="utf-8") as f:
                f.write("\n## "+title+"\n\n"
                        "Only an observed, source-grounded opposite role is listed. A miss by a comparator can coexist with a correct later arm; the receipt lists the affected arms. Valid alternate ordinals are excluded.\n\n"
                        "| ID | Date | Language | Input | Got | Want | Cause |\n|---|---|---|---|---|---|---|\n"+"\n".join(additions)+"\n")
        result=dict(unique=len(groups),new=len(additions),occurrences=len(bindings),**receipts,bindings=bindings)
        write_json(saved,result)
        return result

