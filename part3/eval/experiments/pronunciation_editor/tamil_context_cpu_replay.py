"""Independent CPU replay of the public MuRIL feature extraction; never a batch receipt."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def run(a):
    import torch
    from transformers import AutoModel, AutoTokenizer
    manifest=json.loads((a.pilot/"report.json").read_text())
    if (a.out.exists() or sha(a.sources)!="9904827c5bbe96a491a83514a7e00f9ffcaaa27f23e82e4d2ba1cba67de382b7"
            or manifest["job"]!="190756.cluster" or sha(a.pilot/"features.npz")!=manifest["features_sha"]):
        raise ValueError("new output and exact GPU pilot/inputs required")
    files={**manifest["tokenizer_files"],"config.json":manifest["config_sha"],"pytorch_model.bin":manifest["model_sha"]}
    if any(sha(a.model/k)!=h for k,h in files.items()):raise ValueError("weights or tokenizer differ from A100")
    rows=[json.loads(l) for l in a.sources.read_text().splitlines()]
    if len(rows)!=451 or any(set(r)!={"id","text"} or hashlib.sha256(r["text"].encode()).hexdigest()!=r["id"] for r in rows):
        raise ValueError("incomplete source data")
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True);mdl=AutoModel.from_pretrained(a.model,local_files_only=True).eval()
    start=time.monotonic();fea=[]
    with torch.inference_mode():
        for i in range(0,len(rows),12):
            inp=tok([r["text"] for r in rows[i:i+12]],padding=True,return_tensors="pt")
            hidden=mdl(**inp).last_hidden_state.numpy();look=mdl.get_input_embeddings()(inp.input_ids).numpy()
            for j,token_ids in enumerate(inp.input_ids.numpy()):
                ix,=np.where(token_ids==tok.mask_token_id)[0]
                use=np.array([v not in (tok.mask_token_id,tok.cls_token_id,tok.sep_token_id,tok.pad_token_id) for v in token_ids])
                def mean(x):return x[j,use].mean(axis=0,dtype=np.float64).astype(np.float32) if use.any() else np.zeros(768,dtype=np.float32)  # noqa: B023 - closure left as written (frozen study)
                fea.append(np.stack([mean(look),hidden[j,ix],mean(hidden)]))
    feat=np.stack(fea);ids=[r["id"] for r in rows];idx={k:i for i,k in enumerate(ids)}
    with np.load(a.pilot/"features.npz",allow_pickle=False) as z:
        pids=z["ids"].tolist();diff=np.abs(feat[[idx[k] for k in pids]]-z["features"])
    drift=float(diff.max())
    if drift>.001 or not np.isfinite(feat).all():raise ValueError("independent CPU features differ from GPU pilot: "+str(drift))
    a.out.mkdir(parents=True);np.savez_compressed(a.out/"cpu_features.npz",ids=np.array(ids),features=feat)
    result={"device": "CPU","n": len(rows),"model_sha": files["pytorch_model.bin"],"source_sha": sha(a.sources),"pilot_job": manifest["job"],
                "pilot_source_comparisons": len(pids),"max_pilot_drift": drift,"drift_by_feature": diff.max(axis=(0,2)).tolist(),
                "feature_sha": sha(a.out/"cpu_features.npz"),"seconds": round(time.monotonic()-start,3),"cpu_threads": 4}
    (a.out/"report.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("model","sources","pilot","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();print(run(a))
