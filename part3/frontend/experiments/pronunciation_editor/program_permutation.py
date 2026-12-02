"""Frozen development-only sensitivity to the presentation order of legal edits."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from importlib import metadata
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.order_report import summarize
from eval.experiments.pronunciation_editor.program_report import audit, source_fixes
from eval.experiments.pronunciation_editor.report import (
    paired_interval,
    prediction,
    report,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import request_hash, sha

from .prefix_features import LABELS, extract
from .prefix_features import prepare as original_prepare
from .program_choice import request
from .program_confirm import predict_all
from .program_residual import load_tasks, model_identity
from .train import ARMS


def ordered_request(row, rotate):
    if rotate not in (0,1):
        raise ValueError("only identity or the declared one-place rotation is allowed")
    original = request({k:row[k] for k in ("id","text","lang")})
    if rotate == 0:
        return original
    choices = original["legal_plans"][-1:]+original["legal_plans"][:-1]
    content = json.loads(original["messages"][1]["content"])
    content["edits"] = [{"index": i,"operation": p["operation"],"start": p["start"],"end": p["end"],
                              "source": row["text"][p["start"]:p["end"]]} for i,p in enumerate(choices)]
    return dict(original,policy="source_edit_program_choice_rotated_v1",legal_plans=choices,
                messages=[original["messages"][0],{"role": "user","content": json.dumps(content,ensure_ascii=False,sort_keys=True)}])


def prepare(tokenizer, row, rotate, *, max_tokens=1024):
    """Same frozen token-boundary protocol, with only the declared request edit."""
    req = ordered_request(row,rotate)
    if not 2 <= len(req["legal_plans"]) <= LABELS:
        raise ValueError("complete legal choice set required")
    chat = tokenizer.apply_chat_template(req["messages"],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    endings = [tokenizer(chat+'{"plan": '+str(i),add_special_tokens=False)["input_ids"] for i in range(LABELS)]
    common = 0
    while common < min(map(len,endings)) and len({x[common] for x in endings}) == 1:
        common += 1
    if any(len(x) != common+1 for x in endings) or len({x[-1] for x in endings}) != LABELS:
        raise ValueError("ten distinct single-token continuations required")
    inputs = endings[0][:common]
    if not inputs or len(inputs) > max_tokens:
        raise ValueError("refusing empty or truncated source context")
    result = {"id": row["id"],"input_ids": inputs,"label_token_ids": [x[-1] for x in endings],
                  "plans": req["legal_plans"],"request_sha256": request_hash(req)}
    result["encoding_sha256"] = hashlib.sha256(json.dumps(
        {k:result[k] for k in ("input_ids","label_token_ids","plans")},ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    return result


def semantic_key(plan):
    # Alternative spoken styles and rotated indices are not factual changes.
    return json.dumps({k:plan[k] for k in ("start","end","operation","fact")},ensure_ascii=False,sort_keys=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--numeric-data-dir",type=Path,required=True)
    p.add_argument("--context-data-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError("new immutable order diagnostic required")
    tasks,sources = load_tasks(a.numeric_data_dir,a.context_data_dir,0,0)
    canonical,configs,checked = audit(a.run,tasks)
    a.out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from transformers import AutoTokenizer

    from frontend.fallback.propose import _load_causal
    if not torch.cuda.is_available():
        raise RuntimeError("allocated CUDA required")
    torch.use_deterministic_algorithms(True);torch.manual_seed(4);torch.cuda.manual_seed_all(4)
    manifest = json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    training = json.loads((a.run/"feature_manifest.json").read_text())
    directory = Path(manifest["models"]["baseline"])
    identity = model_identity(directory)
    if identity != training["model"] or {k:metadata.version(k) for k in ("torch","transformers")} != training["versions"]:
        raise ValueError("frozen model/tokenizer/library identity changed")
    tok = AutoTokenizer.from_pretrained(directory,local_files_only=True,fix_mistral_regex=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    rows = [r for v in tasks.values() for pair in v["validation"] for r in (pair["original"],pair["mutation"])]
    saved = read(a.run/"source_features.jsonl"); positions = {r["id"]:i for i,r in enumerate(saved)}
    identity_inputs = [prepare(tok,r,0) for r in rows]
    if any(x != saved[positions[r["id"]]] or x != original_prepare(tok,r) for r,x in zip(rows,identity_inputs)):
        raise ValueError("identity request preparation differs from the complete frozen source encodings")
    rotated = [prepare(tok,r,1) for r in rows]
    seen = set()
    for row, item in zip(rows,rotated):
        cell = (row["provenance"]["spec"],row["lang"])
        if cell not in seen:
            poisoned = dict(row,target_fact=None,target_operation="COPY",target_span=[0,0],context_template="changed")
            if prepare(tok,poisoned,1) != item:
                raise ValueError("gold metadata changed the rotated source features")
            seen.add(cell)
    model = _load_causal(str(directory),torch.bfloat16,"cuda",None,"eager").eval().requires_grad_(False)
    if sha(a.run/"cache/features.pt") != training["feature_sha256"]:
        raise ValueError("training cache changed")
    old = torch.load(a.run/"cache/features.pt",map_location="cpu",weights_only=True)
    starts = sorted({next(i for i,r in enumerate(rows) if r["provenance"]["spec"] == spec and r["lang"] == lang)//8*8
                     for spec,lang in seen})
    differences = []; reference_checks = []
    for start in starts:
        h,v,check = extract(model,tok,identity_inputs[start:start+8],check_full_forward=True)
        ids = [positions[r["id"]] for r in rows[start:start+8]]
        differences.append({"hidden": float((h-old["hidden"][ids]).abs().max()),"logits": float((v-old["logits"][ids]).abs().max())})
        reference_checks.append(check)
    if len(starts) != 6 or any(v > 1e-6 for x in differences for v in x.values()):
        raise ValueError("canonical real features changed before rotation")
    del old
    hidden,logits = [],[]
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start = time.perf_counter()
    for at in range(0,len(rows),8):
        h,v,_ = extract(model,tok,rotated[at:at+8],check_full_forward=at == 0)
        hidden.append(h);logits.append(v)
        if at%256 == 0:
            print(json.dumps({"rotated_rows": min(at+8,len(rows)),"total": len(rows)}),flush=True)
    torch.cuda.synchronize()
    metrics = {"rows": len(rows),"seconds": time.perf_counter()-start,"peak_memory_bytes": torch.cuda.max_memory_allocated()}
    values = {"hidden": torch.cat(hidden),"logits": torch.cat(logits)}
    cache=a.out/"cache";cache.mkdir()
    torch.save(values,cache/"features.pt");write(a.out/"source_features.jsonl",rotated)
    write_json(a.out/"feature_manifest.json",{"metrics": metrics,"model": identity,
        "feature_sha256": sha(cache/"features.pt"),"source_features_sha256": sha(a.out/"source_features.jsonl"),
        "canonical_real_rows": 8*len(starts),"canonical_feature_differences": differences,
        "canonical_full_forward_parity": reference_checks,"metadata_poisoning_cells": len(seen)})
    del model,tok,hidden,logits,h,v
    gc.collect();torch.cuda.empty_cache()
    features={k:v.cuda() for k,v in values.items()}
    actual=predict_all(a.run,configs,tasks,rotated,features,a.out/"rotated")
    summaries,agreements={},{}
    for task, data in tasks.items():
        part=[r for pair in data["validation"] for r in (pair["original"],pair["mutation"])]
        systems={};contrasts=[];agreements[task]={}
        for name in ("frozen_prefix",*ARMS):
            systems["canonical_"+name]=canonical[task][name]
            systems["rotated_"+name]=actual[name][task]
            for prefix in ("canonical_","rotated_"):
                by_id={r["id"]:r for r in systems[prefix+name]}
                systems[prefix+name+"_fixes"]=[prediction(r,source_fixes(r,by_id[r["id"]]["plan"])) for r in part]
            for suffix in ("","_fixes"):
                before,after=[{r["id"]:r for r in systems[prefix+name+suffix]} for prefix in ("canonical_","rotated_")]
                agreements[task][name+suffix]={"rows": len(part),"same_semantic_decision": sum(
                    semantic_key(before[r["id"]]["plan"])==semantic_key(after[r["id"]]["plan"]) for r in part)}
                contrasts.append(("rotated_"+name+suffix,"canonical_"+name+suffix))
        if task=="context":
            summaries[task]=summarize(data["validation"],systems,contrasts)
        else:
            summaries[task]={"reports": {n:report(data["validation"],v) for n,v in systems.items()},
                "contrasts": {x+"_minus_"+y:paired_interval(data["validation"],systems[x],systems[y]) for x,y in contrasts}}
        for name,rows_by_system in systems.items():write(a.out/task/(name+".jsonl"),rows_by_system)
    write_json(a.out/"comparison.json",{"tasks": summaries,"semantic_agreement": agreements,"feature_metrics": metrics,
        "training_audit": checked,"sources": sources,"git_sha": manifest["git_sha"],"rotation": 1,
        "feature_manifest_sha256": sha(a.out/"feature_manifest.json"),"confirmation_read": False,"no_fitting": True,
        "scope": "exposed_development_choice_order_robustness_not_fresh_confirmation"})
    print(json.dumps({"complete": True,"scores": {t:{n:r["slices"]["all"]["complete_edit"] for n,r in x["reports"].items()}
                                               for t,x in summaries.items()},"semantic_agreement": agreements}),flush=True)


if __name__=="__main__":
    main()
