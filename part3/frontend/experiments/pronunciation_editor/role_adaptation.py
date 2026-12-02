"""Matched construction coverage and last-two-layer Sarvam adaptation on the cluster."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from importlib import metadata
from pathlib import Path

from dataset_generation.data.pronunciation_editor.role_constructions import edges
from dataset_generation.data.retrieval_research.supervision import write
from eval.experiments.pronunciation_editor.report import prediction
from frontend.editor.group_program import build as group_head
from frontend.editor.group_program import descriptors
from frontend.editor.residual_program import build as index_head
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .prefix_features import extract, inputs_for, prepare
from .program_residual import model_identity
from .role_study import (
    ARMS,
    GUARD,
    PACK,
    POLICY,
    REHEARSAL,
    WEIGHTS,
    admission,
    bind_heads,
    historical_replay,
    load_inputs,
    reports,
)

RUNTIME = ("frontend/experiments/pronunciation_editor/role_adaptation.py","frontend/experiments/pronunciation_editor/role_study.py",
    "frontend/experiments/pronunciation_editor/prefix_features.py","frontend/experiments/pronunciation_editor/program_choice.py",
    "dataset_generation/data/pronunciation_editor/role_constructions.py","dataset_generation/data/pronunciation_editor/role_frames.py",
    "eval/experiments/pronunciation_editor/role_report.py","eval/experiments/pronunciation_editor/report.py",
    "frontend/editor/group_program.py","frontend/editor/residual_program.py","frontend/editor/model.py","frontend/editor/facts.py",
    "frontend/experiments/pronunciation_editor/test_role_generalization.py")


def lo_ra(linear, rank=8, scale=2.):
    import torch
    from torch import nn
    class Update(nn.Module):
        def __init__(self):
            super().__init__()
            self.base=linear
            for param in linear.parameters(): param.requires_grad_(False)
            self.a=nn.Parameter(torch.empty(rank,linear.in_features,dtype=torch.float32,device=linear.weight.device))
            self.b=nn.Parameter(torch.zeros(linear.out_features,rank,dtype=torch.float32,device=linear.weight.device))
            nn.init.kaiming_uniform_(self.a,a=math.sqrt(5));self.enabled=False
        def forward(self,x):
            y=self.base(x)
            if not self.enabled:return y
            d=torch.nn.functional.linear(torch.nn.functional.linear(x.float(),self.a),self.b)
            return y+(scale*d).to(y.dtype)
    return Update()


def lora_state(modules):
    return {f"{name}.{field}":getattr(module,field) for name,module in modules.items() for field in ("a","b")}


def capture(state):
    return {k:p.detach().cpu().clone() for k,p in state.items()}


def restore(state,values):
    import torch
    if set(values)!=set(state): raise ValueError("incomplete adapter state")
    with torch.no_grad():
        for k,p in state.items(): p.copy_(values[k])


def toggle(modules,enabled):
    for module in modules.values():
        module.enabled=enabled
        for p in (module.a,module.b): p.requires_grad_(enabled);p.grad=None


def configure(base):
    if (type(base).__name__!="MistralForCausalLM" or len(base.model.layers)!=40
            or sum(p.numel() for p in base.parameters())!=23572403200):raise ValueError("pinned 40-layer Sarvam required")
    base.eval()
    for p in base.parameters():p.requires_grad_(False)
    frozen=[(p,p._version,p.data_ptr()) for p in base.parameters()]
    mods={}
    for i in (38,39):
        att=base.model.layers[i].self_attn
        for key in ("q_proj","v_proj"):
            m=lo_ra(getattr(att,key));setattr(att,key,m);mods[f"layer{i}.{key}"]=m
    if sum(p.numel() for p in lora_state(mods).values())!=245760:raise ValueError("unexpected projection dimensions")
    return mods,frozen


def frozen_check(frozen,optimizer=None):
    owned={id(p) for g in optimizer.param_groups for p in g["params"]} if optimizer is not None else set()
    if any(p.requires_grad or p.grad is not None or p._version!=v or p.data_ptr()!=ptr or id(p) in owned for p,v,ptr in frozen):
        raise ValueError("a frozen underlying parameter was updated, replaced or given to the optimizer")


class Pipeline:
    def __init__(self,base,tok):
        self.base,self.tok=base,tok;self.prepared={};self.frozen_batches={}
    def encode(self,row):
        src={k:row[k] for k in ("id","text","lang")};key=(src["id"],src["text"],src["lang"])
        if key not in self.prepared:
            enc=prepare(self.tok,src);enc["descriptors"]=descriptors(src,enc["plans"]);self.prepared[key]=enc
        return self.prepared[key]
    def features(self,rows,*,frozen):
        import torch
        prepared=[self.encode(r) for r in rows]
        key=tuple(p["encoding_sha256"] for p in prepared)
        # Key preserves input order and batch padding geometry. A narrow and
        # broad view may share an ID while containing different source text.
        if frozen and key in self.frozen_batches:return self.frozen_batches[key]
        with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen):
            args=inputs_for(prepared,self.tok.pad_token_id)
            h=self.base.model(**args,use_cache=False,return_dict=True).last_hidden_state[:,-1,:]
            labels=prepared[0]["label_token_ids"]
            v=self.base.lm_head(h).float()[:,labels]
            d=torch.tensor([p["descriptors"]+[[0.]*11]*(10-len(p["plans"])) for p in prepared],device=h.device,dtype=torch.float32)
            result=(h.float().contiguous(),v.contiguous(),d)
        if frozen:
            # Never retain the entire sequence activation through a tensor view.
            self.frozen_batches[key]=tuple(t.detach().clone() for t in result)
            return self.frozen_batches[key]
        return result
    def scores(self,head,rows,adapt):
        h,v,d=self.features(rows,frozen=not adapt);z=head(h,v,d)
        return [row[:len(self.encode(r)["plans"])] for row,r in zip(z,rows,strict=True)]
    def eval_cache(self,evaluation,adapt):
        import torch
        cache={}
        with torch.no_grad():
            for cohort,rows in evaluation.items():
                vs=[self.features(rows[i:i+8],frozen=not adapt) for i in range(0,len(rows),8)]
                cache[cohort]=tuple(torch.cat(col) for col in zip(*vs))
        return cache
    def predict(self,name,head,evaluation,cache):
        import torch
        result={}
        with torch.no_grad():
            for cohort,rows in evaluation.items():
                h,v,d=cache[cohort];entries=[]
                for start in range(0,len(rows),128):
                    s=slice(start,start+128)
                    z=v[s] if head is None else head(h[s],v[s]) if name.startswith("index_") else head(h[s],v[s],d[s])
                    for row,vec in zip(rows[s],z.tolist(),strict=True):
                        plans=self.encode(row)["plans"];scores=vec[:len(plans)]
                        if not all(math.isfinite(x) for x in scores): raise ValueError("nonfinite legal score")
                        pick=max(range(len(scores)),key=scores.__getitem__)
                        entries.append(dict(prediction(row,plans[pick]),logits=scores,pick=pick))
                result[cohort]=entries
        return result


def head_from(name,path):
    import torch
    model=(index_head(5120) if name.startswith("index_") else group_head(5120,rank=4 if name=="group_augmentation" else 256))
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cuda"));return model


def training(arm,a,pipe,mods,frozen,initial,paths,groups,order,numeric,evaluation,cache,probe):
    import torch

    from frontend.editor.model import acceptable, consistency_loss, text_loss
    start=time.perf_counter();adapt=arm in ARMS[2:];name="narrow" if arm==ARMS[0] else "broad"
    restore(lora_state(mods),initial);toggle(mods,adapt)
    head=head_from("wide_augmentation",paths["wide_augmentation"])
    pars=list(head.parameters());groups_opt=[{"params": pars,"lr": 2e-5}]
    if adapt:groups_opt.append({"params": list(lora_state(mods).values()),"lr": 1e-4})
    optimizer=torch.optim.AdamW(groups_opt,weight_decay=.01);frozen_check(frozen,optimizer)
    steps=len(order);warm=max(1,steps//20)
    schedule=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:min((step+1)/warm,max(0.,(steps-step)/max(1,steps-warm))))
    losses=[];adapter_gradient=0.;first_head=capture(head.state_dict())
    for step,(i,pair) in enumerate(zip(order,numeric,strict=True),1):
        cell=groups[name][i];rows=cell["rows"];rehearse=[pair["original"],pair["mutation"]]
        optimizer.zero_grad(set_to_none=True)
        def score_ce(batch):
            inputs=[pipe.encode(r) for r in batch];logits=pipe.scores(head,batch,adapt)
            targets=[acceptable(r,enc["plans"]) for r,enc in zip(batch,inputs,strict=True)]
            return text_loss(logits,targets),logits,inputs
        ce,logits,enc=score_ce(rows);loss=ce*.5;js=ce.new_zeros(())
        if arm=="broad_adapter_consistency":
            lists=[];pre=[];pairs=[]
            for l,r,rel in edges(cell):
                lists.extend((logits[l],logits[r]));pre.extend((enc[l],enc[r]))
                pairs.append({"original": rows[l],"mutation": rows[r],"relation": rel})
            jf,jo=consistency_loss(lists,pre,pairs);js=(jf+jo)/2;loss=loss+.5*js
        if not torch.isfinite(loss):raise ValueError("nonfinite construction training loss")
        loss.backward()
        rehearsal,_,_=score_ce(rehearse)
        if not torch.isfinite(rehearsal):raise ValueError("nonfinite rehearsal loss")
        (.5*rehearsal).backward()
        if adapt:
            grad=max(float(p.grad.abs().max()) for p in lora_state(mods).values() if p.grad is not None)
            adapter_gradient=max(adapter_gradient,grad)
        params=[p for g in optimizer.param_groups for p in g["params"]]
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        losses.append({"step": step,"context_ce": float(ce.detach()),"numeric_ce": float(rehearsal.detach()),"js": float(js.detach()),"grad_norm": float(norm)})
        optimizer.step();schedule.step()
        if step%72==0:print(json.dumps({"arm": arm,"step": step}),flush=True)
    torch.cuda.synchronize();fit_seconds=time.perf_counter()-start
    frozen_check(frozen,optimizer)
    optimizer.zero_grad(set_to_none=True)
    state=capture(head.state_dict()); delta=capture(lora_state(mods)) if adapt else {}
    if not any(not torch.equal(state[k],v) for k,v in first_head.items()): raise ValueError("head did not learn")
    if adapt and (adapter_gradient<=0 or not any(not torch.equal(delta[k],initial[k]) for k in delta)):
        raise ValueError("missing actual adapter update")
    folder=a.out/arm;folder.mkdir()
    torch.save({"head": state,"adapter": delta},folder/"trained.pt");write_json(folder/"trajectory.json",losses)
    with torch.no_grad(): before=[x.clone() for x in pipe.scores(head,probe,adapt)]
    # Reset both pieces before restoring the actual checkpoint.
    restore(lora_state(mods),initial);head=head_from("wide_augmentation",paths["wide_augmentation"])
    saved=torch.load(folder/"trained.pt",map_location="cpu",weights_only=True)
    head.load_state_dict(saved["head"])
    if adapt:restore(lora_state(mods),saved["adapter"])
    elif saved["adapter"]:raise ValueError("head-only checkpoint contains an adapter")
    with torch.no_grad():after=pipe.scores(head,probe,adapt)
    if not all(torch.equal(x,y) for x,y in zip(before,after,strict=True)):raise ValueError("checkpoint reload changed legal scores")
    then=time.perf_counter()
    tested=pipe.eval_cache(evaluation,True) if adapt else cache
    preds=pipe.predict(arm,head,evaluation,tested);torch.cuda.synchronize()
    metrics={"steps": steps,"fit_seconds": fit_seconds,"eval_seconds": time.perf_counter()-then,
        "checkpoint_sha256": sha(folder/"trained.pt"),"trajectory_sha256": sha(folder/"trajectory.json"),"head_changed": True,
        "adapter_parameters": 245760 if adapt else 0,"adapter_max_abs_gradient": adapter_gradient,"frozen_parameter_versions_unchanged": True,
        "exact_reloaded_probe_rows": len(probe),"head_parameters": 1313547,"consistency_weight": .5 if arm==ARMS[-1] else 0.}
    return preds,metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--runs",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--pilot",action="store_true");parser.add_argument("--pilot-report",type=Path)
    a=parser.parse_args()
    if a.pilot==(a.pilot_report is not None):raise ValueError("full needs a successful matching pilot; pilot may not depend on one")
    manifest=json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    if not os.environ.get("JOB_ID") or (a.out.exists() and any(a.out.iterdir())):raise ValueError("fresh allocated role experiment required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from transformers import AutoTokenizer

    from frontend.fallback.propose import _load_causal
    if not torch.cuda.is_available():raise RuntimeError("allocated CUDA required")
    import unittest
    tests=unittest.defaultTestLoader.loadTestsFromName("frontend.experiments.pronunciation_editor.test_role_generalization")
    result=unittest.TextTestRunner(verbosity=2).run(tests)
    if result.testsRun!=5 or not result.wasSuccessful() or result.skipped:raise ValueError("five allocated checks, including real CUDA projection learning, required")
    torch.manual_seed(4);torch.cuda.manual_seed_all(4);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision("highest")
    start=time.perf_counter();a.out.mkdir(parents=True,exist_ok=True)
    groups,dev,evaluation,order,num,schedule=load_inputs(a.data_root,a.pilot);paths,frozen_features=bind_heads(a.runs)
    runtime={f:sha(ROOT/f) for f in RUNTIME};versions={n:metadata.version(n) for n in ("torch","transformers")}
    if versions!=frozen_features["versions"]:raise ValueError("historical model libraries changed")
    if a.pilot_report:
        pilot=json.loads(a.pilot_report.read_text());ex=json.loads((a.pilot_report.parent.parent/"execution.json").read_text())
        if (not pilot["pilot"] or not pilot["complete"] or pilot["runtime_sources"]!=runtime
                or pilot["versions"]!=versions or pilot["git_sha"]!=manifest["git_sha"]
                or ex["git_sha"]!=pilot["git_sha"] or ex["exit_status"]!=0 or not ex["snapshot_verified"]
                or set(pilot["performance"])!=set(ARMS)):raise ValueError("successful identical pilot runtime required")
    directory=Path(manifest["models"]["baseline"])
    if model_identity(directory)!=frozen_features["model"]: raise ValueError("Sarvam files changed from the original learned head")
    tok=AutoTokenizer.from_pretrained(directory,local_files_only=True,fix_mistral_regex=True);tok.padding_side="left"
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model=_load_causal(directory,torch.bfloat16,"cuda",None,"eager");model.eval();pipe=Pipeline(model,tok)
    probe=[groups["broad"][order[0]]["rows"][0],groups["broad"][order[-1]]["rows"][-1]]
    ref_h,ref_v,_=extract(model,tok,[pipe.encode(r) for r in probe],check_full_forward=True)
    mods,frozen=configure(model);initial=capture(lora_state(mods));toggle(mods,True)
    with torch.no_grad(): h,v,_=pipe.features(probe,frozen=False)
    if not torch.equal(h.cpu(),ref_h) or not torch.equal(v.cpu(),ref_v):raise ValueError("zero adapter differs from historical prefix")
    toggle(mods,False);then=time.perf_counter();cache=pipe.eval_cache(evaluation,False);preds={};stats={}
    for n in ("frozen_prefix",*WEIGHTS):
        head=None if n=="frozen_prefix" else head_from(n,paths[n])
        preds[n]=pipe.predict(n,head,evaluation,cache)
    historical=historical_replay(a.runs,preds,a.pilot)
    torch.cuda.synchronize();reference_seconds=time.perf_counter()-then
    # The development/guard scores are not consulted during fitting.
    for arm in ARMS:
        preds[arm],stats[arm]=training(arm,a,pipe,mods,frozen,initial,paths,groups,order,num,evaluation,cache,probe)
        print(json.dumps({"arm": arm,"steps": stats[arm]["steps"],"fit_seconds": stats[arm]["fit_seconds"]}),flush=True)
    toggle(mods,False);frozen_check(frozen)
    with torch.no_grad(): bh,bv,_=pipe.features(probe,frozen=False)
    if not torch.equal(bh.cpu(),ref_h) or not torch.equal(bv.cpu(),ref_v):raise ValueError("disabled underlying model changed")
    files={}
    for n,parts in preds.items():
        for cohort,entries in parts.items():
            f=f"predictions/{n}/{cohort}.jsonl";write(a.out/f,entries);files[f]=sha(a.out/f)
    then=time.perf_counter();scores,contrasts,failures=reports(dev,evaluation,preds)
    write_json(a.out/"schedule.json",schedule);write(a.out/"failures.jsonl",failures)
    result={"policy": POLICY,"pilot": a.pilot,"complete": True,"seed": 4,"data_sha256": PACK,"guard_sha256": GUARD,"numeric_train_sha256": REHEARSAL,
        "git_sha": manifest["git_sha"],"versions": versions,"runtime_sources": runtime,"head_digests": {n:v[2] for n,v in WEIGHTS.items()},
        "selected_step": "fixed_final","allocated_checks_passed": result.testsRun,"zero_adapter_matches_historical_prefix": True,"disabled_backbone_exact_after_fitting": True,
        "model_identity_sha256": hashlib.sha256(json.dumps(frozen_features["model"],sort_keys=True).encode()).hexdigest(),
        "pilot_report_sha256": sha(a.pilot_report) if a.pilot_report else None,"counts": {k:len(v) for k,v in evaluation.items()},
        "performance": stats,"results": scores,"contrasts": contrasts,"admission": admission(scores,contrasts,a.pilot),
        "historical_replay": historical,"reference_seconds": reference_seconds,"report_seconds": time.perf_counter()-then,
        "failed_rows": len(failures),"prediction_files": files,
        "schedule_sha256": sha(a.out/"schedule.json"),"failures_sha256": sha(a.out/"failures.jsonl"),
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),"seconds": time.perf_counter()-start,"fresh_confirmation_read": False,"natural_holdout_read": False}
    write_json(a.out/"report.json",result);print(json.dumps({"complete": True,"pilot": a.pilot,"counts": result["counts"]}),flush=True)

if __name__=="__main__":main()
