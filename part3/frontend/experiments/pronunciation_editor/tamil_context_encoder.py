"""Extract frozen public MuRIL representations from blinded, numeral-free Tamil contexts."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from frontend.experiments.pronunciation_editor.tamil_full_frontend import sources
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

PUBLIC = "e65e3b7aaa3ce16d23fc4218783efd0417880655f8f398e6cb1a111a0de0c95f"
CONFIG = "be7bd5c3ffdc23ce6151d589b6844a9fe488beab2324ac854060ae6ba61fd1af"
SOURCES = {"pilot":("177c6338f9fb2be427567d3f9c4cb85a79a238ed61e936365abcb8d8b4a95937",12),
           "full":("9904827c5bbe96a491a83514a7e00f9ffcaaa27f23e82e4d2ba1cba67de382b7",451)}
KINDS = ("embedding","mask","pooled")


def run(path, mode, out):
    import torch
    from transformers import AutoModel, AutoTokenizer
    rows=sources(path,SOURCES[mode][0]);job=os.environ.get("JOB_ID")
    if len(rows)!=SOURCES[mode][1] or not job or not torch.cuda.is_available() or (out.exists() and any(out.iterdir())):
        raise ValueError("fresh GPU allocation and correctly blinded source required")
    if any(r["text"].count("[MASK]")!=1 or any(c.isdigit() for c in r["text"]) for r in rows):
        raise ValueError("numeric value visible or target missing")
    meta=json.loads(Path(os.environ["RESEARCH_MANIFEST"]).read_text())
    enc=Path(meta["models"]["encoder"])
    if sha(enc/"config.json")!=CONFIG or sha(enc/"pytorch_model.bin")!=PUBLIC:
        raise ValueError("encoder differs from actual public MuRIL spelling checkpoint")
    tokenizer=AutoTokenizer.from_pretrained(enc,local_files_only=True)
    mdl=AutoModel.from_pretrained(enc,local_files_only=True).to("cuda").eval()
    torch.manual_seed(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if mdl.config.hidden_size!=768:raise ValueError("unrecognized hidden dimension")
    begin=time.monotonic()
    @torch.inference_mode()
    def batch(strings):
        inp=tokenizer(strings,return_tensors="pt",padding=True,truncation=False)
        if inp["input_ids"].shape[1]>128:raise ValueError("would truncate masked window")
        inp={k:v.to("cuda") for k,v in inp.items()};ids=inp["input_ids"];mask=ids==tokenizer.mask_token_id
        if not ((mask.sum(1)==1).all()):raise ValueError("tokenizer changed mask")
        # Keep all real context wordpieces incl. [UNK]; exclude special
        # sequence markers, padding and the nominated target.
        words=inp["attention_mask"].bool() & ~mask & (ids!=tokenizer.cls_token_id) & (ids!=tokenizer.sep_token_id)
        denom=words.sum(1,keepdim=True).clamp(min=1)
        hidden=mdl(**inp).last_hidden_state.float()
        lookup=mdl.get_input_embeddings()(ids).float()
        pool=lambda states: (states*words[:,:,None]).sum(1)/denom
        return np.stack([pool(lookup).cpu().numpy(),hidden[mask].cpu().numpy(),pool(hidden).cpu().numpy()],axis=1)
    feat=np.concatenate([batch([r["text"] for r in rows[k:k+16]]) for k in range(0,len(rows),16)])
    checks=sorted({0,len(rows)//2,len(rows)-1});drift=max(float(np.max(np.abs(feat[i]-batch([rows[i]["text"]])[0]))) for i in checks)
    if feat.shape!=(len(rows),3,768) or not np.isfinite(feat).all() or drift>1e-3:
        raise ValueError(f"feature integrity or same-source batch drift: {feat.shape}, {drift}")
    out.mkdir(parents=True,exist_ok=True);target=out/"features.npz"
    np.savez_compressed(target,ids=np.array([r["id"] for r in rows]),features=feat)
    tokfiles={p.name:sha(p) for p in enc.iterdir() if p.name in ("tokenizer.json","tokenizer_config.json","vocab.txt","special_tokens_map.json")}
    report={"job": job,"mode": mode,"n": len(rows),"git_sha": meta["git_sha"],"archive": meta["code_archive_sha256"],"source_sha": sha(path),
                "features_sha": sha(target),"model_sha": PUBLIC,"config_sha": CONFIG,"tokenizer_files": tokfiles,
                "feature_kinds": list(KINDS),"batch": 16,"batch_checks": len(checks),"max_batch_drift": drift,
                "hidden": 768,"dtype": str(feat.dtype),"seconds": round(time.monotonic()-begin,3),"peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                "saw_labels": False,"trained_encoder": False}
    write_json(out/"report.json",report)
    print({k:report[k] for k in ("job","n","seconds","max_batch_drift")},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--sources",type=Path,required=True);p.add_argument("--mode",choices=SOURCES,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args();run(a.sources,a.mode,a.out)
