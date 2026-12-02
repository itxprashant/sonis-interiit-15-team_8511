"""Speaker-excluded delivery diagnostics on the exact waveforms played for the B1 comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


ROOT = Path("<ROOT>")
CHOICES = ((14, 1.), (9, 10.), (11, 1.), (10, 1.), (12, 1.))
RASA_ALIASES = {"rasa_HIN_F":"rasa_hi_f", "rasa_TAM_F":"rasa_ta_f",
                "rasa_HIN_M":"rasa_hi_m", "rasa_TAM_M":"rasa_ta_m"}


def read(path):
    return json.loads(path.read_bytes())


def put(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def prepare(staging, extras):
    hear = Path(__file__).resolve().parents[2]/"hear"
    panel = hear/"b1_joint"
    cases = read(panel/"cases.json")
    expected = {r["key"]:r for r in cases}
    if len(expected)!=51 or sum(r["original48"] for r in cases)!=48:
        raise ValueError("Unexpected audition panels")
    rows = {}
    assets = staging/"assets"
    assets.mkdir(parents=True,exist_ok=True)
    def add(case,arm,path,digest=None,score=None):
        path = path.resolve(strict=True)
        h = sha(path)
        if digest and digest!=h:
            raise ValueError(f"Changed audio file: {path.name}")
        dest = assets/(h+path.suffix.lower())
        if not dest.exists():
            try:
                os.link(path,dest)
            except OSError:
                shutil.copyfile(path,dest)
        x = {k:case[k] for k in ("key","id","lang","spk","emotion","seed","original48","diagnosis")}
        x.update(arm=arm,sha256=h,file="assets/"+dest.name,local_path=Path(os.path.relpath(path,hear)).as_posix())
        if score:
            x.update({k:score[k] for k in ("sim","cer") if k in score})
        if (case["key"],arm) in rows:
            raise ValueError(f"Duplicate case/arm: {case['id']} {arm}")
        rows[(case["key"],arm)] = x
    for case in cases:
        base = hear/"b_frame_plan"
        add(case,"actor",base/case["source_actor"])
        for mode,s in case["old"].items():
            add(case,"plain" if mode=="plain" else "old_"+mode,base/s["path"],s["sha256"],s)
    streams = [(p,s["stage"]+"_"+s["mode"],s) for folder in ("eval","preview")
               for p in sorted((panel/folder).glob("scores_*.json")) for s in read(p)]
    for spec in extras:
        arm,p=spec.split("=",1)
        p=Path(p)
        streams.extend((p,arm,s) for s in read(p))
    for p,arm,s in streams:
        case = expected[s["key"]]
        if any(s[k]!=case[k] for k in ("id","emotion","seed","spk","ref","actor","text","enrollment")):
            raise ValueError(f"Mismatched {p.name} / {s['id']}")
        add(case,arm,p.parent/s["path"],s["sha256"],s)
    put(staging/"requests.json",list(rows.values()))
    print(f"{len(rows)} case/arm pairs, {len(set(r['sha256'] for r in rows.values()))} unique waveforms")


def wavlm():
    sys.path.insert(0,str(ROOT/"emo_wavlm"))
    import wavlm_muffle
    return wavlm_muffle


def fit(folder, rows):
    import numpy as np
    W=wavlm()
    g=W.setup()
    raw = {r["spk"] for r in rows}
    exclude = {RASA_ALIASES.get(s,s) for s in raw}
    names = set(g["spk"])
    absent=exclude-names
    if absent and (not all(s.startswith("esd/") for s in absent) or any(m["corpus"].lower()=="esd" for m in g["meta"])):
        raise ValueError(f"Unknown probe speaker aliases: {absent}")
    result={}
    for f,(layer,lam) in enumerate(CHOICES):
        held = {s for s,fold in g["fold_of"].items() if fold==f} | exclude
        mask, weights=W.train_rows(g,held)
        if set(g["spk"][mask]) & held:
            raise ValueError("Held speaker in emotion-head training")
        features=W.features(g,"raw",layer)
        mu,sd,sol=W.fit(g,features,mask,weights,[lam])
        del features
        w,b=sol[lam]
        result.update({f"{f}_{k}":v for k,v in (("mu",mu),("sd",sd),("w",w),("b",b))})
        print(f"Fit held-speaker head {f}, layer {layer}, {mask.sum()} train rows",flush=True)
    np.savez(folder/"delivery_heads.npz",**result)
    put(folder/"judge.json",dict(held_out=sorted(exclude),absent_from_probe_corpus=sorted(absent),choices=CHOICES, head_sha=sha(folder/"delivery_heads.npz"),
                                  wavlm_code_sha=sha(Path(W.__file__)), recipe="historical Rsel layers + ridge regularizers; five-fold ensemble excluding all evaluation speakers"))


def with_new_outputs(folder,base):
    joint = folder.parent/"b1_joint_20261130_afshz68l"/"eval"
    cases={r["key"]:r for r in read(joint/"cases.json")}
    known={(r["key"],r["arm"]):r for r in base}
    sources=[(joint,"b1_joint/eval","scores_stage2*.json","stage2_"),
             (folder.parent/"b1_selfplan_20261130_SYkRSDJn","b1_selfplan","scores_*.json",""),
             (folder.parent/"b1_donor_20261130_mRYzaq","b1_donor","scores_*.json","")]
    if (folder/"extra_sources.json").exists():
        sources.extend((Path(s["remote"]),s["local"],s["pattern"],s["prefix"]) for s in read(folder/"extra_sources.json"))
    for remote,local,pattern,prefix in sources:
        for part in sorted(remote.glob(pattern)):
            for s in read(part):
                case=cases[s["key"]]
                if any(s[k]!=case[k] for k in ("id","spk","lang","text","ref","actor","seed","emotion","enrollment")):
                    raise ValueError(f"Changed case identity in {part}")
                path=Path(s["path"])
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Unexpected output path in {part}")
                path=(remote/path).resolve(strict=True)
                arm=prefix+s["mode"]
                row={k:case[k] for k in ("id","key","spk","lang","seed","emotion","diagnosis","original48")}
                row.update(arm=arm,file=str(path),sha256=s["sha256"],local_path=local+"/"+s["path"],sim=s["sim"],cer=s["cer"])
                prev=known.get((s["key"],arm))
                if prev and (prev["sha256"]!=row["sha256"] or prev["sim"]!=row["sim"] or prev["cer"]!=row["cer"]):
                    raise ValueError(f"Conflicting scores in {part}")
                known[s["key"],arm]=row
    rows=list(known.values())
    put(folder/"evaluated_requests.json",rows)
    return rows


def acoustics(path,rmvpe):
    import librosa
    import numpy as np
    from plan_frames import frame_prosody
    from tracks import SR,usable,waveform
    y = waveform(path)
    frames = frame_prosody(y)
    hz=np.asarray(rmvpe.infer_from_audio(librosa.resample(y,orig_sr=SR,target_sr=16000),thred=.03)).reshape(-1)
    voiced=usable(hz)
    edge=np.diff(np.r_[False,voiced,False].astype(int))
    lengths=np.flatnonzero(edge==-1)-np.flatnonzero(edge==1)
    active=frames["active"]
    f0=hz[voiced]
    return dict(span_s=len(y)/SR,voiced_fraction=float(voiced.mean()),longest_voiced_s=int(max(lengths,default=0))*.01,
                median_hz=float(np.median(f0)) if f0.size else None,
                pitch_range_st=float(np.ptp(np.percentile(12*np.log2(f0/100.),[10,90]))) if f0.size else None,
                energy_range_db=float(np.ptp(np.percentile(frames["db"][active],[10,90]))),
                high_low_db=float(frames["tilt"][active].mean()))


def score(folder,rows,cache_name="measurements.json"):
    import importlib.util
    import numpy as np
    import torch
    from transformers import AutoFeatureExtractor,AutoModel
    W=wavlm()
    meta=read(folder/"judge.json")
    digest=sha(folder/"delivery_heads.npz")
    if meta["head_sha"]!=digest or not {RASA_ALIASES.get(r["spk"],r["spk"]) for r in rows}<=set(meta["held_out"]):
        raise ValueError("Delivery judge identity or held-speaker coverage changed")
    with np.load(folder/"delivery_heads.npz") as ar:
        heads=dict(ar)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    # The standalone pitch extractor shares the runtime with OmniVoice.
    spec=importlib.util.spec_from_file_location("b1_delivery_rmvpe",ROOT/"third_party/seed-vc/modules/rmvpe.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pitch=mod.RMVPE(str(ROOT/"t1_bench/models_x/rmvpe/rmvpe.pt"),is_half=False,device="cuda:0")
    fe=AutoFeatureExtractor.from_pretrained(W.MODEL)
    net=AutoModel.from_pretrained(W.MODEL).eval().float().cuda()
    cache=folder/cache_name
    all_scores=read(cache) if cache.exists() else {}
    if any(v["head_sha"]!=digest for v in all_scores.values()):
        raise ValueError("Cached scores refer to a different head")
    ordered = sorted(rows,key=lambda r:(not r["diagnosis"],r["key"],r["arm"]))
    verified = set()
    for i,row in enumerate(ordered):
        path=folder/row["file"]
        key=row["sha256"]
        if (path,key) not in verified:
            if sha(path)!=key:
                raise ValueError(f"Corrupt waveform: {row['file']}")
            verified.add((path,key))
        if key in all_scores:
            continue
        with torch.inference_mode():
            samples=fe(W.load16(path),sampling_rate=16000,return_tensors="pt").input_values.cuda()
            states=net(samples,output_hidden_states=True).hidden_states
            predicted=[]
            for fold,(layer,_) in enumerate(CHOICES):
                pooled=states[layer][0].mean(0).float().cpu().numpy().astype(np.float16)
                predicted.append(W.predict(pooled,heads[f"{fold}_mu"],heads[f"{fold}_sd"],
                                           (heads[f"{fold}_w"],heads[f"{fold}_b"])))
            hs=dict(zip(W.E4,np.mean(predicted,axis=0).tolist(),strict=True))
            acoustic=acoustics(path,pitch)
        all_scores[key]=dict(head_sha=digest,heads=hs,**acoustic)
        if row["diagnosis"] or i%10==0:
            put(cache,all_scores)
    put(cache,all_scores)
    print(f"Measured {len(all_scores)} unique waveforms",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("prepare","fit","score"))
    ap.add_argument("folder",type=Path)
    ap.add_argument("--extra",action="append",default=[],help="arm=score shard sharing the B1 evaluation schema")
    a=ap.parse_args()
    if a.mode=="prepare":
        prepare(a.folder,a.extra)
    else:
        rows=read(a.folder/"requests.json")
        if a.mode=="score":
            rows=with_new_outputs(a.folder,rows)
        (fit if a.mode=="fit" else score)(a.folder,rows)
