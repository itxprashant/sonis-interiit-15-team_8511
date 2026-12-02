"""Predict role decisions with the archived MuRIL mask head; no fitting or test labels."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

WINDOWS="d32974b004ebcc8748494ef562f720accb3511b2834200dd40d0037d33f1f7ec"
HEAD="f840622fe848d5a9d57cc4f01b3118aba9450036fe3c4633ee8710b57027bcf7"
WEIGHTS="e65e3b7aaa3ce16d23fc4218783efd0417880655f8f398e6cb1a111a0de0c95f"
EARLIER="9904827c5bbe96a491a83514a7e00f9ffcaaa27f23e82e4d2ba1cba67de382b7"
FEATURES="054d8f021a67b9ea90fa389d10f2c04c2e9384b29e7cab34aab7e452d575a5b7"


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def inputs(path, pin, n):
    if sha(path)!=pin:raise ValueError("masked inputs changed")
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    if (len(rows)!=n or len({r["id"] for r in rows})!=n or
        any(set(r)!={"id","text"} or r["id"]!=hashlib.sha256(r["text"].encode()).hexdigest()
            or r["text"].count("[MASK]")!=1 or any(c.isdigit() for c in r["text"]) for r in rows)):
        raise ValueError("sources must have exactly one masked site and no digits or labels")
    return rows


def choices(logits,empty):
    def th(v):
        bound=np.log(7/3)
        return np.where(v>=bound,1,np.where(v<=-bound,-1,0))
    raw=th(logits);rel=th(logits-empty)
    return raw,np.where(raw==rel,raw,0)


def run(a):
    import torch
    from transformers import AutoModel, AutoTokenizer
    if a.out.exists():raise ValueError("a fresh predictions directory is required")
    if sha(a.head)!=HEAD or sha(a.previous/"features.npz")!=FEATURES:
        raise ValueError("previous fit or calibration anchor archive differs")
    prior=json.loads((a.previous/"report.json").read_text());files=dict(prior["tokenizer_files"])
    files.update({"pytorch_model.bin":WEIGHTS,"config.json":prior["config_sha"]})
    if prior["job"]!="190773.cluster" or any(sha(a.model/k)!=s for k,s in files.items()):
        raise ValueError("model, tokenizer or old job differs")
    training_run=inputs(a.old_sources,EARLIER,451)
    new=inputs(a.windows,WINDOWS,963)
    trained=json.loads(a.head.read_text())["mask"];w=np.array(trained["weights"]);bias=trained["bias"];empty=trained["empty_logit"]
    assert trained["n_train"]==512 and trained["unique_contexts"]==96 and w.shape==(768,)
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    mdl=AutoModel.from_pretrained(a.model,local_files_only=True).eval()
    def extract(rows):
        features=[]
        with torch.inference_mode():
            for i in range(0,len(rows),12):
                inp=tok([r["text"] for r in rows[i:i+12]],padding=True,truncation=False,return_tensors="pt")
                ix=inp.input_ids==tok.mask_token_id
                if inp.input_ids.shape[1]>128 or not (ix.sum(1)==1).all():raise ValueError("context not fully represented")
                features.append(mdl(**inp).last_hidden_state[ix].numpy().copy())
        return np.concatenate(features)
    start=time.monotonic()
    with np.load(a.previous/"features.npz",allow_pickle=False) as arch:
        if arch["ids"].tolist()!=[r["id"] for r in training_run]:raise ValueError("prior source order differs")
        gpu=arch["features"][:,1].astype(np.float64)
    old=extract(training_run).astype(np.float64)
    ref=gpu@w+bias;check=old@w+bias
    if max(abs(ref-check))>.001 or not all(np.array_equal(x,y) for x,y in zip(choices(ref,empty),choices(check,empty))):
        raise ValueError("old cluster mask decisions failed to reproduce")
    x=extract(new);logits=x.astype(np.float64)@w+bias
    if not np.isfinite(logits).all():raise ValueError("nonfinite fresh scores")
    picked,guarded=choices(logits,empty);names={-1:"ID",0:None,1:"Q"}
    a.out.mkdir(parents=True)
    file=a.out/"predictions.jsonl"
    with file.open("w") as f:
        for r,l,k,g in zip(new,logits,picked,guarded,strict=True):
            f.write(json.dumps({"id": r["id"],"logit": float(l),"quantity_probability": float(1/(1+np.exp(-l))),
                                    "mask": names[int(k)],"mask_agree": names[int(g)]},sort_keys=True)+"\n")
    result={"device": "CPU","old_cluster_job": prior["job"],"old_contexts": len(check),"old_posterior_mismatches": 0,"old_agreement_mismatches": 0,
                "max_old_feature_drift": float(np.max(np.abs(gpu-old))),"max_old_logit_drift": float(np.max(np.abs(ref-check))),
                "n": len(new),"fresh_windows_sha": WINDOWS,"head_sha": HEAD,"encoder_sha": WEIGHTS,"predictions_sha": sha(file),
                "training_updates": 0,"seconds": round(time.monotonic()-start,3)}
    (a.out/"report.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("windows","head","old-sources","previous","model","out"):p.add_argument("--"+x,type=Path,required=True)
    print(run(p.parse_args()))
