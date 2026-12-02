"""Replay frozen guard activations with the exact learned head held fixed (CPU, no fitting)."""
from __future__ import annotations

import argparse
import io
import json
import math
import pickle
import re
import time
import zipfile
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import numpy as np

from dataset_generation.data.retrieval_research.supervision import read, write
from frontend.editor.group_program import descriptors
from frontend.experiments.pronunciation_editor.program_choice import request
from frontend.experiments.pronunciation_editor.role_study import (
    ARMS,
    GUARDS,
    WEIGHTS,
    load_inputs,
)
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .report import prediction

CACHE="c972060a664f5fc3e44abbb3c799e785824e2c078dfd8e55992e1df3468e777c"
SOURCE="0fc6cb59d81df7c582c6790dfe1dff7b4341b34fb056bb0b84da020b8654bf03"
REFERENCE="8f634bdeb5e50805866d2d4c56923cba09809ef2e43e9bdbc68277a16a5bd521"
TOLERANCE=.001


def obj(file):
    return json.loads(file.read_text(encoding="utf-8"))


def weights_only_f32(file,digest):
    """Read the small, pinned, contiguous float32 storage subset; no torch import or arbitrary pickle globals."""
    if file.stat().st_size>40_000_000 or sha(file)!=digest:raise ValueError("wrong-sized or unpinned tensor archive")
    with zipfile.ZipFile(file) as z:
        names=z.namelist();meta=[n for n in names if n.endswith("/data.pkl")]
        if len(meta)!=1 or len(names)!=len(set(names)) or sum(x.file_size for x in z.infolist())>40_000_000:
            raise ValueError("unexpected tensor container")
        root=meta[0][:-len("data.pkl")]
        if z.read(root+"byteorder")!=b"little":raise ValueError("little-endian float32 storage required")
        dtype_tag=object()
        def rebuild(storage,offset,shape,stride,requires_grad,hooks,*extra):
            if (offset!=0 or len(shape) not in (1,2) or any(type(n) is not int or n<=0 for n in shape)
                    or tuple(stride)!=((1,) if len(shape)==1 else (shape[1],1)) or math.prod(shape)!=len(storage)
                    or extra or hooks or requires_grad):
                raise ValueError("only complete contiguous gradient-free stored tensors are supported")
            return storage.reshape(shape)
        class Metadata(pickle.Unpickler):
            def find_class(self,module,name):
                allowed={("collections","OrderedDict"):OrderedDict,("torch","FloatStorage"):dtype_tag,
                         ("torch._utils","_rebuild_tensor_v2"):rebuild}
                if (module,name) not in allowed:raise ValueError("unsupported tensor metadata global")
                return allowed[module,name]
            def persistent_load(self,ref):
                if (not isinstance(ref,tuple) or len(ref)!=5 or ref[0]!="storage" or ref[1] is not dtype_tag
                        or not re.fullmatch(r"[0-9]+",ref[2]) or ref[3] not in ("cpu","cuda:0")
                        or type(ref[4]) is not int or not 0<ref[4]<=8_000_000):raise ValueError("not a supported storage reference")
                raw=z.read(root+"data/"+ref[2])
                if len(raw)!=ref[4]*4:raise ValueError("invalid float32 storage length")
                return np.frombuffer(raw,dtype="<f4")
        return Metadata(io.BytesIO(z.read(meta[0]))).load()


def head_shapes(w):
    shapes={"up.weight":(11,256),"down.weight":(256,5120),"bias":(11,)}
    if set(w)!=set(shapes) or any(w[n].shape!=s or not np.isfinite(w[n]).all() for n,s in shapes.items()):
        raise ValueError("complete pinned rank-256 head required")
    return w


def features(runs,data_root):
    d=runs/"editor_group_confirm_01/out/confirmation_features";m=obj(d/"feature_manifest.json")
    if (m["tensor_sha256"]!=CACHE or m["source_features_sha256"]!=SOURCE or not m["source_only"]
            or sha(d/"source_features.jsonl")!=SOURCE):raise ValueError("old source cache changed")
    arrays=weights_only_f32(d/"cache/features.pt",CACHE);h,v=arrays["hidden"],arrays["logits"]
    if (set(arrays)!={"hidden","logits"} or h.shape!=(1440,5120) or v.shape!=(1440,10) or
            not np.isfinite(h).all() or not np.isfinite(v).all()):raise ValueError("invalid complete guard features")
    enc=read(d/"source_features.jsonl");idx={p["id"]:i for i,p in enumerate(enc)}
    _,_,allrows,_,_,_=load_inputs(data_root,False);input_ids={x["id"] for co in GUARDS for x in allrows[co]}
    if len(idx)!=len(enc) or len(idx)!=1440 or set(idx)!=input_ids:raise ValueError("guard identities changed")
    parts={}
    for co in GUARDS:
        rows=allrows[co];ind=[idx[r["id"]] for r in rows];menus=[];group=[]
        for r,i in zip(rows,ind,strict=True):
            src={k:r[k] for k in ("id","text","lang")};opts=request(src)["legal_plans"]
            if opts!=enc[i]["plans"]:raise ValueError("cached source menu changed")
            menus.append(opts);group.append(descriptors(src,opts)+[[0.]*11]*(10-len(opts)))
        parts[co]=(rows,menus,h[ind],v[ind],np.array(group,dtype="float32"))
    return parts


def predict(parts,w):
    head_shapes(w);result={}
    for co,(rows,menus,h,v,d) in parts.items():
        pp=[]
        for at in range(0,len(rows),128):
            s=slice(at,at+128); weight=(h[s]@w["down.weight"].T)@w["up.weight"].T+w["bias"]
            z=v[s]+(d[s]*weight[:,None,:]).sum(axis=-1,dtype="float32")
            if not np.isfinite(z).all():raise ValueError("nonfinite CPU score")
            for r,opts,x in zip(rows[s],menus[s],z,strict=True):
                scores=x[:len(opts)].tolist();i=max(range(len(opts)),key=scores.__getitem__)
                pp.append(dict(prediction(r,opts[i]),pick=i,logits=scores))
        result[co]=pp
    return result


def parity(ours,theirs):
    worst=0.;changed=0
    for p,q in zip(ours,theirs,strict=True):
        if p["id"]!=q["id"]:raise ValueError("control source order changed")
        changed+=p["plan"]!=q["plan"] or p["pick"]!=q["pick"]
        drift=[abs(a-b) for a,b in zip(p["logits"],q["logits"],strict=True)]
        if not drift or not all(math.isfinite(x) for x in drift):raise ValueError("nonfinite or missing comparison scores")
        worst=max(worst,max(drift))
    if changed or not math.isfinite(worst) or worst>TOLERANCE:raise ValueError(f"CPU replay parity failed: {changed} changed, max drift {worst}")
    return {"n": len(ours),"changed": changed,"max_abs_logit_difference": worst}


def compare(rows,on,off):
    counts=defaultdict(Counter)
    for r,a,b in zip(rows,on,off,strict=True):
        if r["id"]!=a["id"] or r["id"]!=b["id"]:raise ValueError("unpaired component comparison")
        for k in ("all",r["lang"],r["lang"]+":"+r["target_operation"]):
            c=counts[k];c["n"]+=1;c["on_correct"]+=a["complete_edit"];c["off_correct"]+=b["complete_edit"]
            c["fixed_by_enabling"]+=a["complete_edit"] and not b["complete_edit"]
            c["regressed_by_enabling"]+=b["complete_edit"] and not a["complete_edit"];c["changed_plan"]+=a["plan"]!=b["plan"]
    return counts


def experiment(runs,data_root,out,historical_only):
    if out.exists():raise ValueError("new immutable component report directory required")
    parts=features(runs,data_root);ref=runs/"editor_source_transfer_01/out";rc=ref/"comparison.json"
    if sha(rc)!=REFERENCE:raise ValueError("historical wide predictions changed")
    hist=obj(rc)["tasks"];verified={}
    for n in ("wide_original","wide_augmentation","wide_consistency"):
        run,arm,digest=WEIGHTS[n];w=weights_only_f32(runs/run/"out"/arm/"head.pt",digest);p=predict(parts,w);verified[n]={}
        for co in GUARDS:
            f=ref/"predictions"/co/(n+".jsonl")
            if sha(f)!=hist[co]["prediction_files"][n]:raise ValueError("historical head control output changed")
            verified[n][co]=parity(p[co],read(f))
    report={"historical_only": historical_only,"complete": True,"cache_sha256": CACHE,"source_feature_sha256": SOURCE,
        "reference_report_sha256": REFERENCE,"tolerance": TOLERANCE,"controls": verified,"no_fitting": True,
        "domains": list(GUARDS),"new_development_rows_read_for_scoring": False}
    artifacts={}
    if not historical_only:
        active=runs/"editor_role_lora_full_01/out";report_path=active/"report.json";audit=active/"independent_role_audit_v1.json"
        rec=obj(audit);r=obj(report_path)
        if rec["pilot"] or not rec["all_checks_pass"] or rec["report_sha256"]!=sha(report_path) or r["pilot"]:
            raise ValueError("independently audited full model required")
        report.update(full_report_sha256=sha(report_path),full_audit_sha256=sha(audit),comparisons={})
        for n in ARMS:
            path=active/n/"trained.pt";ck=weights_only_f32(path,r["performance"][n]["checkpoint_sha256"])
            if set(ck)!={"head","adapter"} or bool(ck["adapter"])!=(n in ARMS[2:]):raise ValueError("wrong trained state")
            off=predict(parts,ck["head"])
            if n in ARMS[:2]:verified[n]={}
            else:report["comparisons"][n]={}
            for co in GUARDS:
                f=f"predictions/{n}/{co}.jsonl"
                if sha(active/f)!=r["prediction_files"][f]:raise ValueError("allocated same-checkpoint scores changed")
                on=read(active/f)
                if n in ARMS[:2]:verified[n][co]=parity(off[co],on)
                else:
                    report["comparisons"][n][co]=compare(parts[co][0],on,off[co])
                    artifacts[f"{n}/{co}.adapter_off.jsonl"]=off[co]
    tmp=out.with_name("."+out.name+".in_progress");tmp.mkdir(parents=True,exist_ok=False)
    for f,rows in artifacts.items():write(tmp/f,rows)
    report["output_hashes"]={f:sha(tmp/f) for f in artifacts}
    write_json(tmp/"report.json",report);tmp.rename(out);return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("runs","data-root","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--historical-only",action="store_true");p.add_argument("--after-cycle",type=Path);a=p.parse_args()
    if a.after_cycle:
        if a.historical_only or a.after_cycle.resolve()!=a.runs.resolve().parent/"cycles/editor_role_lora_v1/status.json":
            raise ValueError("only the full experiment's existing verified receipt can admit this analysis")
        while True:
            state=obj(a.after_cycle)
            if state["terminal"]:
                if state["status"]!="complete_needs_review":raise ValueError("no successful full audit")
                break
            time.sleep(30)
    r=experiment(a.runs,a.data_root,a.out,a.historical_only)
    print(json.dumps({"controls": r["controls"],"out": str(a.out),"comparisons": r.get("comparisons",{})},sort_keys=True))


if __name__=="__main__":main()
