"""Learn a source-role pointer on the cluster; development checks the old head only."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.editor.group_program import build as group_head
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT
from shared.rng import rng_for

from . import source_features
from .program_residual import model_identity
from .role_mentions import OPS, POLICY, locate, select, token_binding
from .role_study import PACK, bind_heads, load_inputs

BASE="editor_role_lora_full_01"
WEIGHTS="0619f51484b7c6c2def20347b35559b4c712929b9bec5c1ff27160ac08fb67a2"
PRIOR="45a041604699cccc827892761ea237c9f7bdfc9432012a5475023baf05cba057"
DECISIONS="0838644edcda34062073c6a0856b058b26375fe0a19b6e2b299e52cb419ceeff"
ARMS=("actual","prototype")
RUNTIME=("frontend/experiments/pronunciation_editor/role_mention_pilot.py",
         "frontend/experiments/pronunciation_editor/role_mentions.py",
         "frontend/experiments/pronunciation_editor/source_features.py",
         "frontend/experiments/pronunciation_editor/ROLE_MENTION_POINTER.md")


def flatten(groups):
    return [(split,cell["id"],row) for split in ("broad","dev") for cell in groups[split] for row in cell["rows"]]


def artifacts(runs):
    folder=runs/BASE/"out"; w=folder/"broad_head/trained.pt"; f=folder/"predictions/broad_head/development.jsonl"
    ex=json.loads((folder.parent/"execution.json").read_text())
    if ([sha(w),sha(folder/"report.json"),sha(f)]!=[WEIGHTS,PRIOR,DECISIONS] or ex["exit_status"]!=0
            or not ex["snapshot_verified"] or ex["git_sha"]!=json.loads((folder/"report.json").read_text())["git_sha"]):
        raise ValueError("expected the verified, completed broad-head study")
    return w,{r["id"]:r for r in read(f)}


def order(cells):
    indices=list(range(len(cells)));rng_for(POLICY,"cell_order").shuffle(indices)
    return indices


def prototypes(records,mentions):
    """Construct 12 training-only means; role 0 is DIGITS, role 1 QUANTITY."""
    import numpy as np
    buckets={}
    for i,r in enumerate(records):
        if r["split"]!="broad":continue
        for role in range(2):
            key=(r["lang"],role,r["positions"][role]);buckets.setdefault(key,[]).append(i)
    count=sum(r["split"]=="broad" for r in records)
    if count not in (144,1152) or len(buckets)!=12 or any(len(ii)!=count//6 for ii in buckets.values()):
        raise ValueError("incomplete balanced training means")
    means={k:mentions[ii,k[1]].mean(axis=0,dtype=np.float32) for k,ii in buckets.items()}
    return np.stack([[means[r["lang"],j,r["positions"][j]] for j in range(2)] for r in records])


def pointer(width,rank=32):
    from torch import nn
    class Pointer(nn.Module):
        def __init__(self):
            super().__init__();self.query=nn.Linear(width,rank,bias=False);self.key=nn.Linear(width,rank,bias=False)
            nn.init.zeros_(self.query.weight)
        def forward(self,h,m,base,signs):
            role=(self.query(h)[:,None,:]*self.key(m)).sum(-1)/math.sqrt(rank)
            return base+((role[:,0]-role[:,1])*.5)[:,None]*signs
    return Pointer()


def binding_record(split,cell,row,prepared):
    """Keep source spans in the same JSON data model before and after archiving."""
    text,lang=row["text"],row["lang"]
    spans=[list(span) for span in locate(text,lang)]
    ii=token_binding(text,lang,prepared);positions=[int(span!=min(spans)) for span in spans]
    fields={k:prepared[k] for k in ("plans","source_token_offsets","source_char_span","encoding_sha256","source_encoding_sha256")}
    return dict(fields,id=row["id"],lang=lang,cell=cell,split=split,positions=positions,spans=spans,mention_indices=ii)


def extract(model,tok,head,cohort,prior,*,expected_parity=144):
    import numpy as np
    import torch
    records=[];hidden=[];mentions=[];index=[];desc=[];forward=None;poison=set()
    for at in range(0,len(cohort),8):
        batch=cohort[at:at+8];enc=[];bindings=[]
        for split,cell,r in batch:
            # Neutral ID: the immutable corpus IDs themselves encode the correct role.
            src={"id": "source","text": r["text"],"lang": r["lang"]}
            p=source_features.prepare(tok,src);rec=binding_record(split,cell,r,p);ii=rec["mention_indices"]
            if r["lang"] not in poison:
                alt=source_features.prepare(tok,dict(src,id=r["id"],target_operation="COPY",target_fact=None))
                if p["source_encoding_sha256"]!=alt["source_encoding_sha256"]:raise ValueError("target metadata leaked")
                poison.add(r["lang"])
            records.append(rec)
            enc.append(p);bindings.append(ii)
            desc.append(p["descriptors"]+[[0.]*11]*(10-len(p["plans"])))
        vals,check=source_features.extract(model,tok,enc,check_full_forward=at==0)
        if check:forward=check
        for j,ii in enumerate(bindings):
            if not all(vals["source_mask"][j,ids].all() for ids in ii):raise ValueError("padding in source span")
            pair=torch.stack([vals["source_tokens"][j,ids].float().mean(0) for ids in ii])
            if torch.equal(pair[0],pair[1]):raise ValueError("role mentions have identical readouts")
            mentions.append(pair)
        hidden.append(vals["hidden"]);index.append(vals["logits"])
    h=torch.cat(hidden);v=torch.cat(index);d=torch.tensor(desc,dtype=torch.float32)
    with torch.no_grad():
        base=torch.cat([head(h[s:s+128].cuda(),v[s:s+128].cuda(),d[s:s+128].cuda()).cpu() for s in range(0,len(h),128)])
    if not all(torch.isfinite(x).all() for x in (base,h,v,*mentions)):raise ValueError("nonfinite model features")
    parity=[];signs=[]
    for i,r in enumerate(records):
        menu=r["plans"];ops=[p["operation"] for p in menu]
        if any(ops.count(op)!=1 for op in OPS):raise ValueError("ambiguous role-to-plan mapping")
        signs.append([(op==OPS[0])-(op==OPS[1]) for op in ops]+[0]*(10-len(menu)))
        if r["split"] in ("dev","exposed_context"):
            old=prior[r["id"]];z=base[i,:len(menu)].tolist();pick=z.index(max(z))
            drift=max(abs(x-y) for x,y in zip(z,old["logits"],strict=True))
            if pick!=old["pick"] or menu[pick]!=old["plan"] or drift>.001:raise ValueError("historical broad-head parity failed")
            parity.append({"id": r["id"],"pick": pick,"max_abs_difference": drift})
    if len(parity)!=expected_parity or len(poison)!=3 or not forward:raise ValueError("incomplete compatibility check")
    arrays={"hidden": h.numpy(),"mentions": torch.stack(mentions).numpy(),"index_logits": v.numpy(),
                "base_logits": base.numpy(),"signs": np.array(signs,dtype=np.float32)}
    return records,arrays,parity,forward


def fit(name,folder,arrays,records,truth,cells,indices,*,training_rows=144):
    import numpy as np
    import torch

    from frontend.editor.model import acceptable
    # Slice at the fit boundary: fitted arms cannot receive development features.
    n=len(cells)*4
    if n!=training_rows or n not in (144,1152) or any(r["split"]!="broad" for r in records) or len(records)!=n:
        raise ValueError("training rows only")
    bank=arrays["mentions"] if name=="actual" else prototypes(records,arrays["mentions"])
    h,m,base,s=(torch.from_numpy(x).to("cuda") for x in (arrays["hidden"],bank,arrays["base_logits"],arrays["signs"]))
    if len(h)!=n or len(m)!=n:raise ValueError("unexpected training rows")
    valid=torch.zeros_like(base,dtype=torch.bool)
    target=[]
    for i,(r,gold) in enumerate(zip(records,truth,strict=True)):
        ids=acceptable(gold,r["plans"])
        if len(ids)!=1 or r["plans"][ids[0]]["operation"]!=gold["target_operation"]:raise ValueError("ambiguous supervised edit")
        valid[i,:len(r["plans"])]=True;target.append(ids[0])
    target=torch.tensor(target,device="cuda")
    torch.manual_seed(4);model=pointer(h.shape[1]).cuda()
    initial={k:p.detach().cpu().clone() for k,p in model.named_parameters()}
    with torch.no_grad():
        if not torch.equal(model(h,m,base,s),base):raise ValueError("pointer perturbed initial scores")
    opt=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.01)
    history=[]
    for step,c in enumerate(indices,1):
        at=slice(4*c,4*c+4);opt.zero_grad(set_to_none=True);z=model(h[at],m[at],base[at],s[at])
        loss=torch.nn.functional.cross_entropy(z.masked_fill(~valid[at],-torch.inf),target[at]);loss.backward()
        grads={k:float(p.grad.abs().max()) for k,p in model.named_parameters()}
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True));opt.step()
        history.append({"step": step,"cell": cells[c]["id"],"ce": float(loss.detach()),"gradients": grads,"preclip_norm": norm})
    if not all(max(e["gradients"][k] for e in history)>0 and not torch.equal(initial[k],p.detach().cpu())
               for k,p in model.named_parameters()):raise ValueError("missing genuine learned update")
    if not all(math.isfinite(e["ce"]) for e in history):raise ValueError("nonfinite fit")
    folder.mkdir();write_json(folder/"trajectory.json",history)
    np.savez(folder/"weights.npz",**{k.split(".")[0]:p.detach().cpu().numpy() for k,p in model.named_parameters()})
    probe=[0,n-1]
    with torch.no_grad():
        z=model(h[probe],m[probe],base[probe],s[probe]);loaded=pointer(h.shape[1]).cuda()
        with np.load(folder/"weights.npz",allow_pickle=False) as stored:
            for k,p in loaded.named_parameters():p.copy_(torch.from_numpy(stored[k.split(".")[0]]))
        r=loaded(h[probe],m[probe],base[probe],s[probe])
        if not torch.equal(z,r):raise ValueError("checkpoint replay failed")
    return {"steps": len(history),"parameters": sum(p.numel() for p in model.parameters()),"reload_indices": probe,
                "probe_logits": z.cpu().tolist(),"zero_initial_scores_equal": True,"checkpoint_reload_exact": True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data-root","runs","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    if not os.environ.get("JOB_ID") or (a.out.exists() and any(a.out.iterdir())):raise ValueError("fresh batch allocation required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import numpy as np
    import torch
    from transformers import AutoTokenizer

    from frontend.fallback.propose import _load_causal
    if not torch.cuda.is_available():raise ValueError("allocated GPU required")
    t=time.perf_counter();torch.manual_seed(4);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision("highest")
    manifest=json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text());a.out.mkdir(exist_ok=True,parents=True)
    groups=select(load_inputs(a.data_root,False)[0]);cohort=flatten(groups)
    if len({r["id"] for _,_,r in cohort})!=288:raise ValueError("training and development IDs overlap")
    weights,previous=artifacts(a.runs);_,old=bind_heads(a.runs);directory=Path(manifest["models"]["baseline"])
    versions={k:metadata.version(k) for k in ("torch","transformers")}
    if model_identity(directory)!=old["model"] or versions!=old["versions"]:raise ValueError("frozen runtime changed")
    tok=AutoTokenizer.from_pretrained(directory,local_files_only=True,fix_mistral_regex=True);tok.padding_side="left"
    if not tok.is_fast:raise ValueError("actual tokenizer offsets required")
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model=_load_causal(directory,torch.bfloat16,"cuda",None,"eager").eval().requires_grad_(False)
    head=group_head(5120,rank=256).eval().requires_grad_(False)
    stored=torch.load(weights,map_location="cpu",weights_only=True)
    if stored["adapter"] or sum(p.numel() for p in model.parameters())!=23572403200:raise ValueError("wrong frozen backbone or head")
    head.load_state_dict(stored["head"])
    then=time.perf_counter()
    records,arrays,parity,forward=extract(model,tok,head,cohort,previous)
    feature_seconds=time.perf_counter()-then
    write(a.out/"records.jsonl",records);write(a.out/"parity.jsonl",parity);np.savez(a.out/"features.npz",**arrays)
    print(json.dumps({"frozen_development_rows": len(parity),"max_abs_drift": max(e["max_abs_difference"] for e in parity)}),flush=True)
    del model,head;torch.cuda.empty_cache()
    schedule=order(groups["broad"]);stats={};fit_seconds={}
    for arm in ARMS:
        then=time.perf_counter()
        stats[arm]=fit(arm,a.out/arm,{k:v[:144] for k,v in arrays.items()},records[:144],
                       [r for _,_,r in cohort[:144]],groups["broad"],schedule)
        fit_seconds[arm]=time.perf_counter()-then
    files={str(f.relative_to(a.out)):sha(f) for f in sorted(a.out.rglob("*")) if f.is_file()}
    result={"complete": True,"pilot": True,"policy": POLICY,"git_sha": manifest["git_sha"],"seed": 4,"pack": PACK,"base_weights": WEIGHTS,
                "prior_report": PRIOR,"prior_predictions": DECISIONS,"versions": versions,"runtime_sources": {s:sha(ROOT/s) for s in RUNTIME},
                "fit_rows": 144,"frozen_development_rows": len(parity),"max_abs_logit_drift": max(x["max_abs_difference"] for x in parity),
                "changed_frozen_decisions": 0,"full_forward": forward,"arms": stats,"files": files,"fit_seconds": fit_seconds,
                "frozen_feature_seconds": feature_seconds,"elapsed_seconds": time.perf_counter()-t,"peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                "fitted_development_scored": False,"natural_holdout_opened": False,"speaker_ratings": 0}
    write_json(a.out/"report.json",result);print(json.dumps({"complete": True,"steps": {k:v["steps"] for k,v in stats.items()}}),flush=True)


if __name__=="__main__":main()
