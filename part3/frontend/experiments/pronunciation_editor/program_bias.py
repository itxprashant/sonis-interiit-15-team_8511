"""A converged, small operation-offset control for the frozen program scores."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.context_report import (
    summarize as context_report,
)
from eval.experiments.pronunciation_editor.order_report import summarize as order_report
from eval.experiments.pronunciation_editor.program_report import audit, source_fixes
from eval.experiments.pronunciation_editor.report import (
    paired_interval,
    prediction,
    report,
)
from frontend.editor.facts import OPERATIONS
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .confirm import parity
from .program_residual import load_tasks
from .train import ARMS

LANGS = ("en", "hi", "ta")
VARIANTS = ("global_offsets", "language_offsets")


def offset_indices(language, choices, *, per_language):
    base = LANGS.index(language)*len(OPERATIONS) if per_language else 0
    return [base+OPERATIONS.index(p["operation"]) for p in choices]


def multi_positive_ce(logits, legal, good, weights):
    if (not legal.any(-1).all() or not good.any(-1).all() or (good & ~legal).any()
            or (weights <= 0).any() or abs(float(weights.sum())-1.) > 1e-10):
        raise ValueError("complete legal positive targets and normalized positive task weights required")
    return ((logits.masked_fill(~legal,float("-inf")).logsumexp(-1)
            -logits.masked_fill(~good,float("-inf")).logsumexp(-1))*weights).sum()


def load_cache(directory):
    import torch
    cfg = json.loads((directory/"feature_manifest.json").read_text())
    expected = cfg.get("feature_sha256",cfg.get("tensor_sha256"))
    if (sha(directory/"cache/features.pt") != expected
            or sha(directory/"source_features.jsonl") != cfg["source_features_sha256"]):
        raise ValueError("frozen source-score cache changed")
    prepared = read(directory/"source_features.jsonl")
    values = torch.load(directory/"cache/features.pt",map_location="cpu",weights_only=True)["logits"].double().cuda()
    if values.shape != (len(prepared),10) or not torch.isfinite(values).all():
        raise ValueError("complete finite frozen score cache required")
    return prepared,values,{p["id"]:i for i,p in enumerate(prepared)}


def fit(tasks, prepared, frozen, indices, *, per_language):
    import torch

    from frontend.editor.model import acceptable
    rows, weights = [], []
    for values in tasks.values():
        part = [r for p in values["train"] for r in (p["original"],p["mutation"])]
        rows.extend(part); weights.extend([1/(len(tasks)*len(part))]*len(part))
    ids = [indices[r["id"]] for r in rows]
    choices = [prepared[i]["plans"] for i in ids]
    base = frozen[ids]
    legal = torch.tensor([[i<len(p) for i in range(10)] for p in choices],device="cuda")
    targets = [acceptable(r,p) for r,p in zip(rows,choices)]
    good = torch.tensor([[i in target for i in range(10)] for target in targets],device="cuda")
    op = [offset_indices(r["lang"],p,per_language=per_language)+[0]*(10-len(p)) for r,p in zip(rows,choices)]
    op = torch.tensor(op,device="cuda")
    weight = torch.tensor(weights,dtype=torch.float64,device="cuda")
    bias = torch.nn.Parameter(torch.zeros(len(OPERATIONS)*(len(LANGS) if per_language else 1),
                                         dtype=torch.float64,device="cuda"))
    optimizer = torch.optim.LBFGS([bias],lr=1.,max_iter=200,tolerance_grad=1e-7,
                                 tolerance_change=1e-12,history_size=30,line_search_fn="strong_wolfe")
    history = []

    def objective():
        ce = multi_positive_ce(base+bias[op],legal,good,weight)
        return ce+1e-4*bias.square().mean(),ce

    def closure():
        optimizer.zero_grad(set_to_none=True)
        total,ce = objective()
        if not torch.isfinite(total):
            raise ValueError("finite operation-offset objective required")
        total.backward()
        history.append({"total": float(total.detach()),"edit_CE": float(ce.detach())})
        return total

    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    optimizer.step(closure)
    total,ce=objective();gradient=torch.autograd.grad(total,bias)[0]
    maximum=float(gradient.abs().max())
    torch.cuda.synchronize()
    if not math.isfinite(maximum) or maximum > 1e-5:
        raise ValueError("operation-offset fit did not converge to the declared gradient tolerance")
    result = {"per_language": per_language,"operations": list(OPERATIONS),"languages": list(LANGS),
        "offsets": bias.detach().cpu().tolist(),"trainable_parameters": bias.numel(),"training_rows": len(rows),
        "regularization_mean_square": 1e-4,"optimizer": "float64_LBFGS_strong_wolfe","maximum_iterations": 200,
        "iterations": optimizer.state[bias]["n_iter"],"closure_evaluations": len(history),"maximum_gradient": maximum,
        "final_edit_CE": float(ce.detach()),"final_objective": float(total.detach()),"history": history,
        "seconds": time.perf_counter()-start,"peak_memory_bytes": torch.cuda.max_memory_allocated(),
        "equal_task_weight": True,"train_only": True,"consistency_loss": False,"hidden_states_used": False,
        "backbone_loaded": False,"cached_score_fitting_only": True,"seed": 4}
    return result


def predict(pairs, prepared, frozen, indices, fitted):
    import torch
    rows = [r for p in pairs for r in (p["original"],p["mutation"])]
    bias = torch.tensor(fitted["offsets"],dtype=torch.float64,device="cuda")
    values = []
    for row in rows:
        index=indices[row["id"]];choices=prepared[index]["plans"]
        offsets=offset_indices(row["lang"],choices,per_language=fitted["per_language"])
        logits=frozen[index,:len(choices)]+bias[offsets]
        if not torch.isfinite(logits).all():
            raise ValueError("finite calibrated legal scores required")
        pick=int(logits.argmax())
        values.append(dict(prediction(row,choices[pick]),pick=pick,logits=logits.tolist()))
    return values


def compare(pairs, systems, *, balanced=False, numeric=False, exposed_confirmation=False):
    rows=[r for p in pairs for r in (p["original"],p["mutation"])]
    for name,values in list(systems.items()):
        by_id={r["id"]:r for r in values}
        systems[name+"_fixes"]=[prediction(r,source_fixes(r,by_id[r["id"]]["plan"])) for r in rows]
    contrasts=[(variant+suffix,control+suffix) for variant in VARIANTS
               for control in ("frozen_prefix","augmentation","consistency") for suffix in ("","_fixes")]
    if balanced:
        result=order_report(pairs,systems,contrasts)
    else:
        result={"reports": {name:report(pairs,v) for name,v in systems.items()}} if numeric else context_report(pairs,systems,contrasts)
        result["contrasts"]={a+"_minus_"+b:dict(paired_interval(pairs,systems[a],systems[b]),
            scope="posthoc_control_on_exposed_confirmation" if exposed_confirmation else "selected_development",
            intervals_descriptive=True, fresh_confirmation_claim=False) for a,b in contrasts}
    result["exposed_confirmation"] = exposed_confirmation
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--numeric-data-dir",type=Path,required=True)
    p.add_argument("--context-data-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--exposed-context-run",type=Path)
    p.add_argument("--exposed-context-pairs",type=Path)
    a=p.parse_args()
    if bool(a.exposed_context_run) != bool(a.exposed_context_pairs):
        p.error("both explicitly exposed context inputs are required together")
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError("new immutable bias-control run required")
    tasks,sources=load_tasks(a.numeric_data_dir,a.context_data_dir,0,0)
    residual,_,checked=audit(a.run,tasks)
    a.out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.use_deterministic_algorithms(True);torch.manual_seed(4);torch.cuda.manual_seed_all(4)
    prepared,frozen,indices=load_cache(a.run)
    zero={"per_language": False,"offsets": [0.]*len(OPERATIONS)}
    zero_parity={t:parity(residual[t]["frozen_prefix"],predict(v["validation"],prepared,frozen,indices,zero))
                 for t,v in tasks.items()}
    write_json(a.out/"zero_parity.json",zero_parity)
    fitted={}
    for name in VARIANTS:
        fitted[name]=fit(tasks,prepared,frozen,indices,per_language=name=="language_offsets")
        write_json(a.out/(name+".json"),fitted[name])
        print(json.dumps({"fitted": name,"parameters": fitted[name]["trainable_parameters"],
              "gradient": fitted[name]["maximum_gradient"],"seconds": fitted[name]["seconds"]}),flush=True)
    comparisons={}
    for task,values in tasks.items():
        systems=dict(residual[task])
        systems.update({name:predict(values["validation"],prepared,frozen,indices,cfg) for name,cfg in fitted.items()})
        comparisons[task]=compare(values["validation"],systems,balanced=task=="context",numeric=task=="numeric")
        for name, predictions in systems.items():write(a.out/"validation"/task/(name+".jsonl"),predictions)
    macro={name:sum(comparisons[t]["reports"][name]["slices"]["all"]["accuracy"] for t in tasks)/len(tasks)
           for name in ("frozen_prefix",*VARIANTS)}
    selected=max(macro,key=macro.__getitem__)
    manifest=json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    config={"git_sha": manifest["git_sha"],"training_audit": checked,"sources": sources,"seed": 4,
        "augmented_rows_only": True,"equal_task_weight": True,"selection": "raw_equal_task_macro; zero_then_global_then_language_on_ties",
        "selected": selected,"validation_macro": macro,"original_corpus_holdout_read": False,
        "prior_feature_manifest_sha256": sha(a.run/"feature_manifest.json"),
        "exposed_context_accessed_during_fitting": False}
    write_json(a.out/"config.json",config);write_json(a.out/"validation_comparison.json",comparisons)
    bound={str(path.relative_to(a.out)):sha(path) for path in [a.out/"config.json",a.out/"zero_parity.json",
           a.out/"validation_comparison.json",*[a.out/(name+".json") for name in VARIANTS],
           *sorted((a.out/"validation").rglob("*.jsonl"))]}
    write_json(a.out/"freeze.json",{"files": bound,"all_fitting_and_validation_selection_complete": True})
    # No further fit/selection is performed after this freeze.
    fitted={name:json.loads((a.out/(name+".json")).read_text()) for name in VARIANTS}
    if a.exposed_context_run:
        prior=a.exposed_context_run
        previous=json.loads((prior/"comparison.json").read_text())
        execution=json.loads((prior.parent/"execution.json").read_text())
        if (execution["exit_status"] != 0 or previous["confirmation_sha256"] != sha(a.exposed_context_pairs)
                or not previous["no_fitting_or_selection_on_confirmation"]):
            raise ValueError("a completed, explicitly already exposed context evaluation is required")
        pairs=read(a.exposed_context_pairs)
        if len(pairs)!=360 or any(r["provenance"]["spec"]!="context_confirmation_v3"
                                  for pair in pairs for r in (pair["original"],pair["mutation"])):
            raise ValueError("only the already evaluated constructed v3 cohort is allowed here")
        other,other_logits,other_indices=load_cache(prior/"confirmation_features")
        systems={name:read(prior/(name+".jsonl")) for name in ("frozen_prefix",*ARMS)}
        check=parity(systems["frozen_prefix"],predict(pairs,other,other_logits,other_indices,zero))
        systems.update({name:predict(pairs,other,other_logits,other_indices,cfg) for name,cfg in fitted.items()})
        result=compare(pairs,systems,exposed_confirmation=True)
        result.update(fit_freeze_sha256=sha(a.out/"freeze.json"),prior_report_sha256=sha(prior/"comparison.json"),
            input_sha256=sha(a.exposed_context_pairs),zero_parity=check,no_fitting_on_these_rows=True,
            fresh_confirmation_claim=False)
        for name,values in systems.items():write(a.out/"exposed_context"/(name+".jsonl"),values)
        write_json(a.out/"exposed_context_comparison.json",result)
    print(json.dumps({"complete": True,"selected": selected,"validation_macro": macro,
        "scores": {t:{n:r["slices"]["all"]["complete_edit"] for n,r in v["reports"].items()} for t,v in comparisons.items()}}),flush=True)


if __name__=="__main__":
    main()
