"""Render the final expanded B1 with predicted, recorded and tag-only conditioning on matched inputs."""
import argparse
import gc
import hashlib
import json
import os
import re
import tarfile
from collections import defaultdict
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

from b1_four_plan import B1, LABELS, ROOT, RUNS, V2, digest, read, write

FINAL = RUNS / "b1_expanded_20261129_g4CHMm"
FIT = RUNS / "b1_pitch_b4_20261129_PrIANM"
WEIGHTS = FINAL / "baseline/adapter_J3"
MODES = {"plain", "tag_only", "predicted_plan", "recording_plan"}


def requests(work, name):
    rows = read(work / (name + ".json"))
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicated requests")
    for r in rows:
        if (not re.fullmatch(r"[a-zA-Z0-9_-]{1,120}", r["key"]) or r["lang"] not in ("en", "hi", "ta")
                or r["emotion"] not in LABELS or r["enrollment"] not in ("neutral", "matched")
                or not set(r["modes"]) <= MODES or ("recording_plan" in r["modes"] and not r["actor"])
                or not r["text"].strip() or not r["ref_text"].strip() or r["text"].strip() == r["ref_text"].strip()):
            raise ValueError(r)
    return rows


def tracks(work, rows):
    from tracks import file_for

    (work / "tracks").mkdir(exist_ok=True)
    roots = [FINAL, B1, V2, RUNS / "emo_f0_v3b_20261128/main", RUNS / "emo_f0_d_20261128/main",
             RUNS / "b1_four_plan_20261129_nFCUYO", RUNS / "b1_hindi4_20261129_GkNsLk/predictor_tracks",
             RUNS / "b1_hi_enroll_20261129_2Kscj6"]
    sources = sorted({r["ref"] for r in rows} | {r["actor"] for r in rows if "recording_plan" in r["modes"]})
    missing = []
    for p in sources:
        if not Path(p).is_file():
            raise FileNotFoundError(p)
        dest = file_for(work, p)
        if dest.is_file():
            continue
        candidate = next((x for root in roots if (x := file_for(root, p)).is_file()), None)
        if candidate:
            dest.symlink_to(candidate)
        else:
            missing.append(p)
    return missing


def extract_pitch(work, missing):
    import librosa
    import numpy as np
    from modules.rmvpe import RMVPE
    from tracks import SR, file_for, waveform

    if missing:
        model = RMVPE(str(ROOT / "t1_bench/models_x/rmvpe/rmvpe.pt"), is_half=False, device="cuda:0")
    for p in missing:
        y = librosa.resample(waveform(p), orig_sr=SR, target_sr=16000)
        hz = np.asarray(model.infer_from_audio(y, thred=.03), dtype=np.float32).reshape(-1)
        if hz.size < 15 or not np.isfinite(hz).all():
            raise ValueError(p)
        dest = file_for(work, p)
        tmp = dest.with_suffix(".part.npy")
        np.save(tmp, hz, allow_pickle=False)
        tmp.replace(dest)


def prepare(work, name, rows, chunks):
    import numpy as np
    import torch
    from b1_four_plan import oracle
    from b_emoprompt_plans import enrollment_statistics
    from prosody_planner import LS, PS, TS, ProsodyTransformer, predicted
    from semantic_pitch import EMOTIONS, embeddings

    if tuple(EMOTIONS) != LABELS or read(FINAL / "baseline/train_done.json")["epochs"] != 2:
        raise ValueError("Wrong planner vocabulary or incomplete checkpoint")
    stats = enrollment_statistics(work, {r["ref"] for r in rows})
    sentences = sorted({r["text"] for r in rows})
    cached = {s:i for i,s in enumerate(read(FIT / "texts.json"))}
    bank = np.load(FIT / "bank.npy", mmap_mode="r")
    missing = [s for s in sentences if s not in cached]
    extra = embeddings(missing, "cuda", work / (name + "_features.npz")) if missing else {}
    features = np.stack([bank[cached[s]] if s in cached else extra[s] for s in sentences]).astype(np.float16)
    device = torch.device("cuda:0")
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cudnn.enabled = False
    checkpoint = torch.load(V2 / "prosody_joint.pt", map_location="cpu", weights_only=False)
    if checkpoint["model"]["emotion.weight"].shape[0] != len(LABELS):
        raise ValueError("Expected the original frozen four-emotion joint planner")
    net = ProsodyTransformer(features.shape[-1]).to(device).eval()
    net.load_state_dict(checkpoint["model"])
    mean, sd = checkpoint["norm"]
    text_i = {s:i for i,s in enumerate(sentences)}
    condition = []
    for r in rows:
        hz, db, tilt = stats[r["ref"]]
        condition.append([(hz - 7)/8, (db - mean[0])/sd[0], (tilt - mean[1])/sd[1]])
    inputs = [torch.tensor([text_i[r["text"]] for r in rows], device=device),
              torch.tensor([LABELS.index(r["emotion"]) for r in rows], device=device),
              torch.tensor(condition, device=device, dtype=torch.float32)]
    prediction = predicted(net, inputs, torch.from_numpy(features).to(device), device)
    @lru_cache(maxsize=None)
    def actor_plan(actor, reg, db, tilt):
        return oracle(work, actor, dict(register=reg, ref_db=db, ref_tilt=tilt))
    for i,r in enumerate(rows):
        reg, db, tilt = stats[r["ref"]]
        r["plan_data"] = entry = dict(register=reg, ref_db=db, ref_tilt=tilt)
        if "predicted_plan" in r["modes"]:
            entry["plan"] = dict(pitch=((prediction["p_level"][i]+prediction["p_shape"][i])*PS).tolist(),
                                 voiced=(prediction["voice"][i] >= 0).astype(int).tolist(),
                                 loud=((prediction["l_level"][i]+prediction["l_shape"][i])*LS).tolist(),
                                 tilt=float(prediction["tilt"][i]*TS))
        if "recording_plan" in r["modes"]:
            entry["oracle"] = actor_plan(r["actor"], reg, db, tilt)
    provenance = dict(checkpoint=str(WEIGHTS), adapter_sha256=digest(WEIGHTS/"adapter_model.safetensors"),
                      conditioner_sha256=digest(WEIGHTS/"condition.pt"), predictor=str(V2/"prosody_joint.pt"),
                      predictor_sha256=digest(V2/"prosody_joint.pt"), predictor_inputs=["text","emotion","enrollment"],
                      plan_points=64, pilot_or_batch=name, requests_sha256=digest(work/(name+".json")))
    folder = work / name
    folder.mkdir(exist_ok=True)
    write(folder/"provenance.json", provenance)
    for rank in range(chunks):
        write(folder/f"chunk_{rank:03}.json", rows[rank::chunks])
    write(folder / "ready.json", dict(rows=len(rows), chunks=chunks, modes=sum(len(r["modes"]) for r in rows)))
    print("Prepared", name, len(rows), "requests,", len(missing), "uncached texts", flush=True)


class Worker:
    def __init__(self):
        import torch
        from adapter import model
        from control3c import Control
        from peft import PeftModel
        self.net = model().eval()
        self.net.llm = PeftModel.from_pretrained(self.net.llm, WEIGHTS).eval()
        self.ctrl = Control(self.net.config.llm_config.hidden_size).to(self.net.device).eval()
        self.ctrl.load_state_dict(torch.load(WEIGHTS/"condition.pt", map_location=self.net.device, weights_only=True))
        self.ctrl.attach(self.net)
        self.decoder = self.scorer = None

    def synth(self, row, mode, path):
        import numpy as np
        import soundfile as sf
        import torch
        from plan_frames import build_plan
        from tracks import SR
        entry = row["plan_data"]
        source = {"recording_plan":"oracle", "predicted_plan":"plan"}.get(mode)
        self.ctrl.curve = self.ctrl.provider = None
        self.ctrl.emotion = 0 if mode == "plain" else LABELS.index(row["emotion"])
        if source:
            self.ctrl.provider = lambda n: build_plan(entry, source, source, n, entry["register"], (entry["ref_db"],entry["ref_tilt"]))
        with torch.inference_mode(), (self.net.llm.disable_adapter() if mode=="plain" else nullcontext()):
            torch.manual_seed(row["seed"])
            y = self.net.generate(text=row["text"], language=row["lang"], ref_audio=row["ref"],ref_text=row["ref_text"])[0]
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        if len(y) < SR//5 or not np.any(y) or not np.isfinite(y).all():
            raise ValueError(path)
        if source and (self.ctrl.curve is None or self.ctrl.curve.pitch is None or self.ctrl.curve.loud is None):
            raise ValueError(f"Missing plan at synthesis: {path}")
        path.parent.mkdir(exist_ok=True,parents=True)
        temp=path.with_suffix(".part.wav")
        sf.write(temp,y,SR,subtype="PCM_16");temp.replace(path)

    def score(self, work, by_language, provenance):
        import torch
        from b1_pitch_speaker import SpeakerScorer
        from p2bench import MODELS, WHISPER, cer, load16
        from speech_timing import speech_timing
        from transformers import pipeline
        if self.decoder is None:
            gc.collect(); torch.cuda.empty_cache()
            self.scorer = SpeakerScorer()
            self.decoder = pipeline("automatic-speech-recognition",model=str(MODELS/"whisper-large-v3"),
                                    torch_dtype=torch.float16,device="cuda:0")
        scores=[]
        for lang, items in by_language.items():
            for start in range(0,len(items),12):
                batch=items[start:start+12]
                asr=self.decoder([dict(raw=load16(work/path,30),sampling_rate=16000) for _,_,path in batch],
                                 batch_size=12,generate_kwargs={"language":WHISPER[lang],"task":"transcribe"})
                for (r,mode,path),hyp in zip(batch,asr,strict=True):
                    wav=work/path
                    info={k:r[k] for k in ("key","id","spk","lang","text","ref","ref_text","seed","emotion","enrollment","actor")}
                    actor=r["actor"]
                    seconds,gaps=speech_timing(wav)
                    scored=dict(**info, mode=mode,path=str(path),sha256=digest(wav),hypothesis=hyp["text"],
                                sim=self.scorer.similarity(wav,r["ref"]),cer=cer(r["text"],hyp["text"]),speech_seconds=seconds,
                                adapter_sha256=provenance["adapter_sha256"] if mode!="plain" else None,
                                conditioner_sha256=provenance["conditioner_sha256"] if mode!="plain" else None,
                                predictor_sha256=provenance["predictor_sha256"] if mode=="predicted_plan" else None)
                    if actor and Path(actor).is_file():
                        duration, actor_gaps=speech_timing(actor)
                        scored.update(actor_seconds=duration,duration_ratio=seconds/duration,gap_delta_seconds=gaps-actor_gaps)
                    scores.append(scored)
        return scores


def run(work, name, first=0):
    import fcntl
    from itertools import chain
    folder=work/name
    chunks=read(folder/"ready.json")["chunks"]
    provenance=read(folder/"provenance.json")
    worker=None
    for i in chain(range(first,chunks),range(first)):
        code=f"{name}_{i:03}"
        dest=work/f"scores_{code}.json"
        package=work/f"scores_{code}.tar"
        with (folder/f"{i:03}.lock").open("a") as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if package.exists():continue
            by_language=defaultdict(list)
            rows=read(folder/f"chunk_{i:03}.json")
            if worker is None and rows:
                worker=Worker()
            for r in rows:
                for mode in r["modes"]:
                    path=Path("audio")/mode/(r["key"]+".wav")
                    if not (work/path).exists():worker.synth(r,mode,work/path)
                    by_language[r["lang"]].append((r,mode,path))
            scores=worker.score(work,by_language,provenance) if by_language else []
            write(dest,scores)
            temp=package.with_suffix(".part.tar")
            with tarfile.open(temp,"w") as arc:
                for s in scores:arc.add(work/s["path"],arcname=s["path"])
                arc.add(dest,arcname=dest.name)
            temp.replace(package)
            print("Completed",code,len(scores),"renders",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("track_list","extract_pitch","prepare","worker"))
    p.add_argument("work",type=Path);p.add_argument("name")
    p.add_argument("number",type=int,nargs="?",default=1);a=p.parse_args()
    if a.stage=="track_list":write(a.work/(a.name+"_missing.json"),tracks(a.work,requests(a.work,a.name)))
    elif a.stage=="extract_pitch":extract_pitch(a.work,read(a.work/(a.name+"_missing.json")))
    elif a.stage=="prepare":prepare(a.work,a.name,requests(a.work,a.name),a.number)
    else:run(a.work,a.name,a.number)
