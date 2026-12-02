"""Paired five-case diagnosis and the original held-out 48 for both joint-training stages."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re


SITE = Path(__file__).resolve().parents[2] / "hear/b_frame_plan"
OUT = SITE.parent / "b1_joint"
MODES = ("predicted", "tag", "recording")


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build_cases():
    from final_b1_grid import canonical, request_key
    five = read(SITE / "plan_comparison/five_inputs.json")["cases"]
    diag = {r["id"]: r for r in five}
    raw = re.search(r'<script type="application/json" id="data">(.*?)</script>',
                    (SITE / "index.html").read_text(encoding="utf-8"), re.S)[1]
    grid = json.loads(raw)["grid"]
    rows = {r["id"]: r for panel in ("held", "hi_dev", "final_ta_held") for r in grid[panel]}
    held = [r["id"] for r in grid["held"]]
    order = list(dict.fromkeys([*diag, *held]))
    if len(diag) != 5 or len(held) != 48 or len(order) != 51:
        raise ValueError("Unexpected case panels")
    requests = {r["key"]: r for r in read(SITE / "final_b1/requests.json")}
    cases = []
    for ident in order:
        source = rows[ident]
        emotion = source["source_emotion"]
        cell = source["emotions"][emotion]
        key = Path(cell["variants"]["final_b1_predicted_plan"]).stem
        r = dict(requests[key])
        r.pop("modes")
        if (request_key(r) != key or r["enrollment"] != "neutral" or r["emotion"] != emotion or
                any(r[k] != source[k] for k in ("id", "text", "seed", "spk", "ref_text")) or
                r["lang"] != source.get("lang","en")):
            raise ValueError(ident)
        old = {}
        for name, variant in (("plain", "plain"), ("tag", "final_b1_tag_only"),
                              ("predicted", "final_b1_predicted_plan"), ("recording", "final_b1_recording_plan")):
            rel = cell["variants"][variant]
            old[name] = dict(cell["metrics"].get(variant, {}), path=rel, sha256=sha(SITE / rel))
        r.update(old=old, source_ref=cell["ref"], source_actor=cell["actor"], original48=ident in held)
        r["diagnosis"] = ident in diag
        if ident in diag:
            case = diag[ident]
            if (case["key"] != key or any(canonical(case[k]) != canonical(r[k]) for k in ("ref", "actor")) or
                    any(old[m]["sha256"] != case[m + "_plan"]["audio_sha256"] for m in ("predicted", "recording"))):
                raise ValueError(f"Five-input comparison identity changed: {ident}")
            r["stats"] = [case[k] for k in ("enrollment_register_st", "enrollment_db", "enrollment_tilt_db")]
            r["input_digests"] = {k: case[k + "_source_sha256"] for k in ("ref", "actor")}
            r["native"] = {m: {k: case[m + "_plan"][k] for k in ("pitch", "voiced", "loud", "tilt")}
                           for m in ("predicted", "recording")}
        cases.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "cases.json", cases)
    print("Matched 5 diagnosis / 48 original / 51 unique, verified 204 existing control WAVs")


def enroll_and_oracle(source, row):
    import numpy as np
    if row["diagnosis"]:
        for k, digest in row["input_digests"].items():
            if sha(Path(row[k])) != digest:
                raise ValueError(f"Changed {k} for {row['id']}")
        return row["stats"], row["native"]["recording"]
    from b1_expanded_render import english_plans, reference
    # All remaining cases are original English 48 with the expanded baseline's
    # canonical recorded plan and its original neutral enrollment.
    entry = english_plans()[row["id"]]
    reg, (db, tilt) = reference(source, row["ref"])
    oracle = entry["oracle"]
    return (reg, db, tilt), dict(pitch=(np.asarray(oracle["pitch"]) + entry["register"] - reg).tolist(),
                                 voiced=oracle["voiced"], loud=oracle["loud"],
                                 tilt=float(np.clip(oracle["tilt"] + entry["ref_tilt"] - tilt, -15, 15)))


def run(work, source, stage, rank, world):
    import numpy as np
    import soundfile as sf
    import torch
    from b1_joint_data import JointData
    from b1_joint_model import JointB1, predict_plan
    from prosody_planner import ProsodyTransformer
    from p2bench import MODELS, WHISPER, cer, load16
    from b1_pitch_speaker import SpeakerScorer
    from speech_timing import speech_timing
    from transformers import pipeline

    if rank not in range(world):
        raise ValueError(rank)
    folder = work / "eval"
    cases = read(folder / "cases.json")
    if len(cases) != 51 or sum(r["diagnosis"] for r in cases) != 5 or sum(r["original48"] for r in cases) != 48:
        raise ValueError("Missing evaluation cases")
    marker = read(work / stage / "done.json")
    checkpoint = work / stage / marker["artifact"]
    digest = sha(checkpoint)
    if marker["coverage"] != [42462, 42462] or digest != marker["artifact_sha256"]:
        raise ValueError("Incomplete or changed training checkpoint")
    data = JointData(source, work / "data")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if not all(np.array_equal(x,y) for x,y in zip(saved["norm"],data.norm,strict=True)):
        raise ValueError("Training and evaluation normalization differ")
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    planner = ProsodyTransformer(data.text_width)
    if stage == "stage1":
        planner.load_state_dict(saved["model"])
    model = JointB1(source, source / "baseline/adapter_J3", planner)
    if stage == "stage2":
        model.load_trainable_state_dict(saved["model"])
    del saved
    model.eval()
    modes = ("predicted",) if stage == "stage1" else MODES
    sim = decoder = None
    for diagnosis, name in ((True, "first5"), (False, "remaining")):
        rows = [r for r in cases if r["diagnosis"] == diagnosis][rank::world]
        scores_path = folder / f"scores_{stage}_{name}_{rank:02}_{world:02}.json"
        if scores_path.exists():
            previous = read(scores_path)
            expected = {(r["key"],m) for r in rows for m in modes}
            if ({(s["key"],s["mode"]) for s in previous} != expected or len(previous) != len(expected) or
                    any(s["checkpoint"] != digest or sha(folder/s["path"]) != s["sha256"] for s in previous)):
                raise ValueError(f"Existing evaluation conflicts: {scores_path}")
            continue
        grouped = defaultdict(list)
        for r in rows:
            stats, grid = enroll_and_oracle(source, r)
            x = data.inputs([r["text"]], [r["emotion"]], [stats], "cuda")
            y = {k: torch.as_tensor([v], dtype=torch.float32, device="cuda") for k,v in grid.items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                pitch, logits, loud, tilt = predict_plan(model.planner, x)
                native = dict(pitch=pitch[0].cpu().tolist(), voiced=(logits[0]>=0).cpu().int().tolist(),
                              loud=loud[0].cpu().tolist(), tilt=float(tilt.item()))
            for mode in modes:
                dest = Path("audio") / stage / mode / (r["key"]+".wav")
                audio = np.asarray(model.generate(r, x, mode=mode, target=y if mode=="recording" else None),
                                   dtype=np.float32).reshape(-1)
                if not np.isfinite(audio).all() or not np.any(audio) or len(audio) < 4800:
                    raise ValueError(f"Invalid synthesis for {r['id']} / {mode}")
                path = folder / dest
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".part.wav")
                sf.write(tmp, audio, 24000, subtype="PCM_16")
                tmp.replace(path)
                grouped[r["lang"]].append((r, mode, dest.as_posix(), native if mode=="predicted" else None))
        if grouped and decoder is None:
            sim = SpeakerScorer()
            decoder = pipeline("automatic-speech-recognition", model=str(MODELS/"whisper-large-v3"),
                               torch_dtype=torch.float16, device="cuda:0")
        result = []
        for lang, group in grouped.items():
            for start in range(0, len(group), 8):
                chunk = group[start:start+8]
                audio = [dict(raw=load16(folder / rel,30),sampling_rate=16000) for r,m,rel,g in chunk]
                hyps = decoder(audio, batch_size=8, generate_kwargs={"language":WHISPER[lang],"task":"transcribe"})
                for (r, mode, rel, native), hyp in zip(chunk, hyps, strict=True):
                    path = folder / rel
                    seconds, _ = speech_timing(path)
                    s = {k:r[k] for k in ("id","key","text","spk","lang","emotion","seed","enrollment","ref","actor")}
                    s.update(stage=stage, mode=mode, path=rel, sha256=sha(path), checkpoint=digest,
                             case_manifest=sha(folder/"cases.json"), hypothesis=hyp["text"], speech_seconds=seconds,
                             cer=cer(r["text"],hyp["text"]), sim=sim.similarity(path,r["ref"]))
                    if native is not None:
                        s["native"] = native
                    result.append(s)
        write(scores_path,result)
        print("Completed",scores_path.name,len(result),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("cases","render"))
    p.add_argument("--work",type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--stage",choices=("stage1","stage2"))
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--world",type=int,default=1)
    a=p.parse_args()
    if a.command=="cases":
        build_cases()
    else:
        run(a.work,a.source,a.stage,a.rank,a.world)
