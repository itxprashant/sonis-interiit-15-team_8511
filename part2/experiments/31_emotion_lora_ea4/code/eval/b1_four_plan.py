"""Matched B1 listening renders from a four-emotion predictor or a recorded performance."""
import argparse
import hashlib
import json
import tarfile
from functools import lru_cache
from pathlib import Path

ROOT = Path("<ROOT>")
RUNS = ROOT / "t1_bench/runs"
B1 = RUNS / "emo_f0_branchB_20261128/b1_r32_frametag"
V2 = RUNS / "pitch_semantic_v2_20261127"
LABELS = ("neutral", "happy", "angry", "sad")
ARMS = ("four_emotion_plan", "recording_plan")
CODES = ("NEU", "HAP", "ANG", "SAD")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_rows(work):
    cases = read(B1 / "eval.json")
    actors = read(work / "manifest.json")
    if len(cases) != 48 or {r["id"] for r in cases} != set(actors):
        raise ValueError("Canonical case set differs from actor source mapping")
    rows = []
    for r in cases:
        a = actors[r["id"]]
        if any(a[k] != r[k] for k in ("spk", "seed", "text")) or r["text"] == r["ref_text"]:
            raise ValueError(r)
        for emo, code in zip(LABELS, CODES):
            name = a["actors"][emo]["file"]
            actor, line, feeling, _ = Path(name).stem.split("_")
            if [actor, line] != r["id"].split("_")[1:3] or feeling != code or name != Path(name).name:
                raise ValueError(name)
            candidates = [RUNS / "emo_cr" / pack / "wav" / name for pack in ("crema", "crema_af")]
            path = next(p for p in candidates + [work / name] if p.is_file())
            row = dict(r, emotion=emo, actor=str(path))
            del row["emotional"]
            rows.append(row)
    return rows


def paths(work):
    from tracks import file_for

    rows = source_rows(work)
    inputs = sorted({r[k] for r in rows for k in ("ref", "actor")})
    (work / "tracks").mkdir(exist_ok=True)
    missing = []
    for path in inputs:
        dest = file_for(work, path)
        if dest.is_file():
            continue
        candidates = [file_for(source, path) for source in (B1, V2)]
        hit = next((p for p in candidates if p.is_file()), None)
        if hit:
            dest.symlink_to(hit)
        else:
            missing.append(path)
    write(work / "need_pitch.json", missing)
    write(work / "rows.json", rows)
    print(len(inputs), "inputs;", len(missing), "new RMVPE tracks", flush=True)


def predict(work, rows):
    import numpy as np
    import torch
    from plan_frames import frame_prosody, reference_stats
    from prosody_planner import LS, PS, TS, ProsodyTransformer, predicted
    from semantic_pitch import EMOTIONS
    from tracks import load_pitch, median, waveform

    @lru_cache(maxsize=None)
    def enrollment(path):
        db, tilt = reference_stats(frame_prosody(waveform(path)))
        return median(load_pitch(work, path)), db, tilt

    if tuple(EMOTIONS) != LABELS:
        raise ValueError("Planner emotion vocabulary mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(V2 / "prosody_joint.pt", map_location="cpu", weights_only=False)
    if checkpoint["model"]["emotion.weight"].shape[0] != 4:
        raise ValueError("Expected four learned emotion embeddings")
    sentences = sorted({r["text"] for r in rows})
    with np.load(V2 / "prosody_context_full.npz") as archive:
        lookup = {text: i for i, text in enumerate(archive["texts"].tolist())}
        features = torch.from_numpy(archive["features"][[lookup[s] for s in sentences]]).to(device)
    net = ProsodyTransformer(features.shape[-1]).to(device).eval()
    net.load_state_dict(checkpoint["model"])
    stats = [enrollment(r["ref"]) for r in rows]
    mean, std = checkpoint["norm"]
    arrays = [torch.tensor([sentences.index(r["text"]) for r in rows], device=device),
              torch.tensor([LABELS.index(r["emotion"]) for r in rows], device=device),
              torch.tensor([[(f0-7)/8, (db-mean[0])/std[0], (tilt-mean[1])/std[1]] for f0, db, tilt in stats],
                           device=device, dtype=torch.float32)]
    prediction = predicted(net, arrays, features, device)
    plans = {}
    for i, (r, (register, db, tilt)) in enumerate(zip(rows, stats)):
        plans[r["id"], r["emotion"]] = dict(register=register, ref_db=db, ref_tilt=tilt, plan=dict(
            pitch=((prediction["p_level"][i]+prediction["p_shape"][i])*PS).tolist(),
            voiced=(prediction["voice"][i] >= 0).astype(int).tolist(),
            loud=((prediction["l_level"][i]+prediction["l_shape"][i])*LS).tolist(),
            tilt=float(prediction["tilt"][i]*TS)))
    return plans


def pitch_cpu(work):
    import librosa
    import numpy as np
    import torch
    from modules.rmvpe import RMVPE
    from tracks import SR, file_for, waveform

    model = RMVPE(str(ROOT/"t1_bench/models_x/rmvpe/rmvpe.pt"), is_half=False, device="cpu")
    for path in read(work / "need_pitch.json"):
        y = librosa.resample(waveform(path), orig_sr=SR, target_sr=16000)
        with torch.inference_mode():
            hz = np.asarray(model.infer_from_audio(y, thred=.03), dtype=np.float32)
        if hz.size < 15 or not np.isfinite(hz).all():
            raise ValueError(path)
        np.save(file_for(work, path), hz, allow_pickle=False)


def oracle(work, actor, stats):
    import numpy as np
    from plan_frames import frame_prosody
    from tracks import load_pitch, semitones, usable, waveform

    grid = (np.arange(64) + .5) / 64
    hz = load_pitch(work, actor)
    good = usable(hz)
    pos = np.clip(grid * len(hz) - .5, 0, len(hz)-1)
    voiced = good[np.rint(pos).astype(int)]
    if good.sum() < 8 or voiced.sum() < 5:
        raise ValueError(f"Unusable pitch for {actor}")
    pitch = np.interp(pos, np.flatnonzero(good), semitones(hz[good])) - stats["register"]
    frames = frame_prosody(waveform(actor))
    active = frames["active"]
    db = frames["db"]
    pos = np.clip(grid * len(db)-.5, 0, len(db)-1)
    loud = np.interp(pos, np.flatnonzero(active), db[active]) - stats["ref_db"]
    return dict(pitch=np.clip(pitch,-24,24).tolist(), voiced=voiced.astype(int).tolist(),
                loud=np.clip(loud,-24,24).tolist(), tilt=float(np.clip(frames["tilt"][active].mean()-stats["ref_tilt"],-15,15)))


def prepare(work):
    rows = read(work / "rows.json")
    # Only these three inference inputs reach the deployable predictor.
    inputs = [{k: r[k] for k in ("id", "text", "ref", "emotion")} for r in rows]
    plans = predict(work, inputs)
    entries = []
    for r in rows:
        entry = plans[r["id"], r["emotion"]]
        entries.append(dict(r, **entry, oracle=oracle(work, r["actor"], entry)))
    write(work / "plans.json", entries)


def render(work, idx):
    import numpy as np
    import soundfile as sf
    import torch
    from adapter import model
    from b_enroll_seed_score import score
    from control3c import Control
    from peft import PeftModel
    from plan_frames import build_plan

    emotion = LABELS[idx % 4]
    arm = ARMS[idx // 4]
    mode = "oracle" if arm == "recording_plan" else "plan"
    dest = work / "out" / arm / emotion
    dest.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read(work / "plans.json") if r["emotion"] == emotion]
    if len(rows) != 48:
        raise ValueError("Expected 48 rows per condition")
    weights = B1 / "adapter_J3"
    net = model().eval()
    net.llm = PeftModel.from_pretrained(net.llm, weights).eval()
    ctl = Control(net.config.llm_config.hidden_size).to(net.device).eval()
    ctl.load_state_dict(torch.load(weights / "condition.pt", map_location=net.device, weights_only=True))
    ctl.attach(net)
    ctl.emotion = LABELS.index(emotion)
    with torch.inference_mode():
        for row in rows:
            path = dest / (row["id"]+".wav")
            if path.is_file():
                continue
            ctl.provider = lambda n: build_plan(row, mode, mode, n, row["register"], (row["ref_db"], row["ref_tilt"]))
            ctl.curve = None
            torch.manual_seed(row["seed"])
            wave = net.generate(text=row["text"], language=row["lang"], ref_audio=row["ref"], ref_text=row["ref_text"])[0]
            wave = np.asarray(wave, dtype=np.float32).reshape(-1)
            if (not ctl.curve or ctl.curve.pitch is None or ctl.curve.loud is None or not np.isfinite(wave).all()
                    or len(wave) < 4800 or not np.any(wave)):
                raise ValueError(path)
            temp = path.with_suffix(".part.wav")
            sf.write(temp, wave, 24000, subtype="PCM_16")
            temp.replace(path)
    del net, ctl
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    score(rows, dest, dest / "scores.json")


def pack(work):
    import wave

    planfile = work / "plans.json"
    rows = read(planfile)
    scoring = {}
    with tarfile.open(work / "b1_four_plan.tar", "w") as archive:
        for arm in ARMS:
            for emo in LABELS:
                folder = work / "out" / arm / emo
                scores = read(folder / "scores.json")
                if [r["id"] for r in scores] != [r["id"] for r in rows if r["emotion"] == emo]:
                    raise ValueError(folder)
                scoring[arm,emo] = scores
                archive.add(folder/"scores.json", arcname=f"{arm}/{emo}/scores.json")
                for row in scores:
                    path = folder / (row["id"] + ".wav")
                    with wave.open(str(path)) as f:
                        if (f.getsampwidth(),f.getnchannels(),f.getframerate()) != (2,1,24000) or f.getnframes() < 4800:
                            raise ValueError(path)
                    archive.add(path, arcname=f"{arm}/{emo}/{path.name}")
        manifest = dict(checkpoint=str(B1/"adapter_J3"), predictor=str(V2/"prosody_joint.pt"),
                        predictor_sha256=digest(V2/"prosody_joint.pt"),
                        predictor_inputs=["text embedding", "emotion", "pitch, loudness, tilt of supplied enrollment"],
                        enrollment="neutral", grid=64, arms=list(ARMS), emotions=list(LABELS),
                        cases=[{k:r[k] for k in ("id","spk","seed","emotion","text","ref","ref_text","actor")} for r in rows])
        write(work/"out/manifest.json",manifest)
        archive.add(work/"out/manifest.json", arcname="manifest.json")
        archive.add(planfile, arcname="plans.json")
    for (arm,emo),cases in scoring.items():
        print(arm, emo, *[round(sum(r[k] for r in cases)/len(cases),5) for k in ("sim","cer")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("paths","pitch_cpu","prepare","render","pack"))
    p.add_argument("work", type=Path)
    p.add_argument("index", type=int, nargs="?")
    a = p.parse_args()
    if a.stage == "render":
        render(a.work, a.index)
    else:
        {"paths":paths, "pitch_cpu":pitch_cpu, "prepare":prepare, "pack":pack}[a.stage](a.work)
