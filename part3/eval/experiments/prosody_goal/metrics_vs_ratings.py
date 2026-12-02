"""Card measures against the E5 listener ratings: python eval/experiments/prosody_goal/metrics_vs_ratings.py (needs the answers JSON in /tmp/pgoal/e5in and the private keys)."""
import collections
import csv
import json
import sys

sys.path.insert(0, ".")
from eval.experiments.prosody_goal import card as C

rows=[]
for lang in ("hi","ta"):
    ans=json.load(open(f"/tmp/pgoal/e5in/e5_{lang}_1_answers.json"))  # noqa: SIM115 - handle lifetime kept as written
    codes=json.load(open(f"outputs/prosody_goal/private/key_e5_{lang}.json"))["codes"]  # noqa: SIM115 - handle lifetime kept as written
    out=f"outputs/prosody_goal/runs/s5_{lang}_01/out"
    feats={r["id"]:r for r in C.from_run(out)} if hasattr(C,"from_run") else {}
    clips={r["id"]:r for r in csv.DictReader(open(out+"/measures/clips.csv",encoding="utf-8"))}  # noqa: SIM115 - handle lifetime kept as written
    for a in ans["answers"]:
        cid=codes.get(a["code"])
        if not cid or a.get("natural") not in ("yes","no"): continue
        f=feats.get(cid,{}); c=clips.get(cid,{})
        rows.append({"lang": lang,"clip": cid,"natural": 1 if a["natural"]=="yes" else 0,
            "pitch_span": f.get("pitch_span_st"),"energy_span": f.get("energy_span_db"),"rushed": f.get("rushed_index"),
            "switch_share": f.get("switch_share"),"unmarked": float(c.get("unmarked_pauses") or 0),"rate": float(c.get("articulation_rate") or 0),
            "marked_share": (float(c["marked_pauses"])/float(c["marked_boundaries"])) if c.get("marked_boundaries") not in (None,"","0") else None})
def auc(x,y):
    p=[a for a,b in zip(x,y) if b==1]; n=[a for a,b in zip(x,y) if b==0]
    if not p or not n: return None
    s=sum((a>b)+0.5*(a==b) for a in p for b in n); return s/(len(p)*len(n))
print("n",len(rows), collections.Counter((r["lang"],r["natural"]) for r in rows))
for k in ("pitch_span","energy_span","rushed","switch_share","unmarked","rate","marked_share"):
    for lang in ("hi","ta","all"):
        sub=[r for r in rows if (lang=="all" or r["lang"]==lang) and r[k] is not None and r[k]==r[k]]
        a=auc([r[k] for r in sub],[r["natural"] for r in sub])
        print(f"{k:13s} {lang:3s} n={len(sub):2d} AUC(natural higher)={a if a is None else round(a,2)}")
