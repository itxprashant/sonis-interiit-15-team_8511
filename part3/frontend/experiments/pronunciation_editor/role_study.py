"""Pinned inputs, balanced exposure and CPU report reconstruction for the role study."""
from __future__ import annotations

import json
from collections import defaultdict

from dataset_generation.data.pronunciation_editor.role_constructions import sha, verify
from dataset_generation.data.retrieval_research.supervision import read
from eval.experiments.pronunciation_editor.role_report import (
    contrast,
    row_report,
    summarize,
)
from frontend.experiments.pronunciation_editor.program_choice import request
from shared.rng import rng_for

POLICY="sarvam_role_construction_adaptation_v1"
PACK="4d4832981606fbf810d93633f379a2ccd59de9306a5a1e3143abe169f5699aa8"
GUARD="4bae337044876f6b5bf24f8dc97a84e062bd439a8a64ca28e489cd46441acd83"
REHEARSAL="b99fd9137785a517d1c87dddf27860489c99bd48fd405d8954394b5df976cf3b"
FEATURE="1493d4e9447ae344df2667c5c031a127fd029732c28fbcd42a855e52c8a25868"
WEIGHTS={
    "index_original":("editor_residual_full_01","original","c71b892128b21e26b71667f97b5799311106b65c6ad8257f620cd32f9d932a72"),
    "index_augmentation":("editor_residual_full_01","augmentation","b2d330b79cb8286f614e1c288f90e83d2b2df8b9a7d5b37da01a7d6655d11408"),
    "index_consistency":("editor_residual_full_01","consistency","80525e77f20810ecc5800a1c3b6f294dec60310cf2975cc9b412ce887b86ca42"),
    "group_augmentation":("editor_group_full_01","augmentation","92d752b1b1880781cba8908a369eba11268a3172303b3826080c0a848c46420e"),
    "wide_original":("editor_source_full_01","wide_original","5c0be3d11642ea24c1c22fed6520f1109cb600dc3530fbce4ef9d9a5efdee064"),
    "wide_augmentation":("editor_source_full_01","wide_augmentation","c3804795d14b62c0ed7b68499305fe8082357d943c7d78c3942fd5439dfc59dc"),
    "wide_consistency":("editor_source_full_01","wide_consistency","b1c90907a8922356d59b19d6aba2eebe84fe967dc369588d86b17b907893230c"),
}
ARMS=("narrow_head","broad_head","broad_adapter","broad_adapter_consistency")
POLICIES=("frozen_prefix",*WEIGHTS,*ARMS)
GUARDS=("exposed_numeric","exposed_context")
COHORTS=("development",*GUARDS)
CONTRASTS=((ARMS[1],ARMS[0]),(ARMS[2],ARMS[1]),(ARMS[3],ARMS[2]))


def load_inputs(data_root,pilot):
    data=data_root/"role_constructions_v1"; old=data_root/"backbone_full_v1"; train=data_root/"mechanical_editor_v1/train.pairs.jsonl"
    if (sha(data/"manifest.json"),sha(old/"manifest.json"),sha(train))!=(PACK,GUARD,REHEARSAL):
        raise ValueError("only the three specified source packs may enter this study")
    groups=verify(data); dev=groups["dev"]
    if pilot: dev=[c for c in dev if c["replicate"]==0 and c["order"]==0]
    evaluation={"development":[r for c in dev for r in c["rows"]]}
    manifest=json.loads((old/"manifest.json").read_text())
    for cohort in GUARDS:
        file=manifest["cohorts"][cohort]["source"]
        if sha(old/file)!=manifest["files"][file]: raise ValueError("old exposed source changed")
        rows=[r for pair in read(old/file) for r in (pair["original"],pair["mutation"])]
        if len(rows)!=720: raise ValueError("both historical guards must contain 720 rows")
        if pilot: rows=[r for lang in ("en","hi","ta") for r in [x for x in rows if x["lang"]==lang][:8]]
        evaluation[cohort]=rows
    order=list(range(len(groups["broad"])));rng_for(POLICY,"schedule").shuffle(order)
    if pilot: order=[next(i for i in order if groups["broad"][i]["lang"]==lang) for lang in ("en","hi","ta")]
    pairs=read(train);buckets=defaultdict(list)
    for p in pairs:buckets[p["original"]["lang"],p["original"]["kind"]].append(p)
    keys=sorted(buckets)
    for key in keys:rng_for(POLICY,"rehearsal",*key).shuffle(buckets[key])
    num=[buckets[keys[j%len(keys)]][(j//len(keys))%len(buckets[keys[j%len(keys)]])] for j in range(len(order))]
    schedule=[{"cell": groups["broad"][i]["id"],"numeric_pair": p["id"]} for i,p in zip(order,num,strict=True)]
    return groups,dev,evaluation,order,num,schedule


def reports(dev,evaluation,preds):
    import math
    if set(preds)!=set(POLICIES): raise ValueError("all eight frozen controls and four fitted arms required")
    results={};failures=[]
    for name,parts in preds.items():
        if set(parts)!=set(COHORTS):raise ValueError("every construction and both guards required")
        results[name]={}
        for cohort,rows in evaluation.items():
            checked=row_report(rows,parts[cohort])
            for r,p in zip(rows,parts[cohort],strict=True):
                menu=request({k:r[k] for k in ("id","text","lang")})["legal_plans"];v=p["logits"]
                if (len(v)!=len(menu) or not all(math.isfinite(x) for x in v)
                        or p["pick"]!=max(range(len(v)),key=v.__getitem__) or p["plan"]!=menu[p["pick"]]):
                    raise ValueError("saved execution must be the actual legal argmax")
                if not checked[r["id"]]["complete_edit"]:failures.append({"policy": name,"cohort": cohort,"id": r["id"]})
            if cohort=="development":
                results[name][cohort]=summarize(dev,parts[cohort]);continue
            results[name][cohort]={}
            for lang in ("all","en","hi","ta"):
                rr=[r for r in rows if lang=="all" or r["lang"]==lang]
                results[name][cohort][lang]={"n": len(rr),"correct": sum(checked[r["id"]]["complete_edit"] for r in rr),
                    "by_role": {op:{"n": len(z),"correct": sum(checked[r["id"]]["complete_edit"] for r in z)}
                             for op in sorted({r["target_operation"] for r in rr}) if (z:=[r for r in rr if r["target_operation"]==op])}}
    contrasts={l+"-minus-"+r:contrast(dev,preds[l]["development"],preds[r]["development"]) for l,r in CONTRASTS}
    return results,contrasts,sorted(failures,key=lambda x:(x["policy"],x["cohort"],x["id"]))


def bind_heads(runs):
    paths={name:runs/run/"out"/arm/"head.pt" for name,(run,arm,_) in WEIGHTS.items()}
    if any(sha(p)!=WEIGHTS[n][2] for n,p in paths.items()):raise ValueError("historical learned control changed")
    f=runs/"editor_source_full_01/out/feature_manifest.json"
    if sha(f)!=FEATURE:raise ValueError("trained backbone identity changed")
    return paths,json.loads(f.read_text())


def historical_replay(runs,predictions,pilot):
    old=runs/"editor_group_confirm_01/out"; wide=runs/"editor_source_transfer_01/out"
    for d,h in ((old,"bf4ad23e1667e6fab885cfb59d934cc9b987b3db296a128d2b3bfa3364953e1b"),
                (wide,"8f634bdeb5e50805866d2d4c56923cba09809ef2e43e9bdbc68277a16a5bd521")):
        if sha(d/"comparison.json")!=h:raise ValueError("previous confirmation/transfer report changed")
    previous={d:json.loads((d/"comparison.json").read_text())["tasks"] for d in (old,wide)}
    checks={}
    for n in ("frozen_prefix",*WEIGHTS):
        checks[n]={}
        for cohort in GUARDS:
            if n.startswith("wide_"):
                d=wide;key=cohort;f=wide/"predictions"/cohort/(n+".jsonl")
            else:
                d=old;key=cohort.removeprefix("exposed_");f=old/key/(n+".jsonl")
            if sha(f)!=previous[d][key]["prediction_files"][n]:raise ValueError("historical prediction hash changed")
            rows=read(f);table={r["id"]:r for r in rows};this=predictions[n][cohort]
            if (len(table)!=720 or len(this)!=(24 if pilot else 720) or len({r["id"] for r in this})!=len(this)
                    or any(r["id"] not in table or len(r["logits"])!=len(table[r["id"]]["logits"]) for r in this)):
                raise ValueError("incorrect historical comparison alignment")
            changes=sum(r["plan"]!=table[r["id"]]["plan"] for r in this)
            drift=max(abs(x-y) for r in this for x,y in zip(r["logits"],table[r["id"]]["logits"],strict=True))
            checks[n][cohort]={"rows": len(this),"changed_plans": changes,"max_logit_difference": drift}
            if not pilot and changes:raise ValueError("a complete historical control changed its executed decisions")
    return checks


def admission(results,contrasts,pilot):
    adapter,control=results["broad_adapter"],results["broad_head"]
    a,h=(x["development"]["lang:ta"]["by_role"] for x in (adapter,control))
    criteria={"positive_tamil_construction_interval": contrasts["broad_adapter-minus-broad_head"]["ta"]["ci95"][0]>0,
        "improved_tamil_identifier": a["DIGITS"]["correct"]>h["DIGITS"]["correct"],
        "preserved_tamil_quantity": a["QUANTITY"]["correct"]>=h["QUANTITY"]["correct"],
        "preserved_en_hi": all(adapter["development"]["lang:"+l]["correct"]>=control["development"]["lang:"+l]["correct"] for l in ("en","hi")),
        "preserved_numeric_each_language": all(adapter["exposed_numeric"][l]["correct"]>=control["exposed_numeric"][l]["correct"] for l in ("en","hi","ta"))}
    return {"criteria": criteria,"eligible_for_separate_confirmation": not pilot and all(criteria.values()),
                "tamil_development_vs_best_frozen_index": adapter["development"]["lang:ta"]["correct"]-max(
                    results[n]["development"]["lang:ta"]["correct"] for n in WEIGHTS if n.startswith("index_")),
                "no_confirmation_opened": True}
