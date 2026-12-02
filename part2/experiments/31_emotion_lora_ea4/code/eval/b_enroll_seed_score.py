"""Paired raw / F0-preserving Seed-VC comparison using the competition CER and SIM."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def score(rows, audio_folder, output_json, *, files=None, language="en"):
    """Score identically named single-speaker WAV files against each case's actual enrollment."""
    import torch
    from b1_pitch_speaker import ROOT, SpeakerScorer
    from p2bench import cer, load16
    from transformers import pipeline

    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate case IDs")
    if language not in ("en", "hi") or any(row["lang"] != language for row in rows):
        raise ValueError("Whisper language must match every target in this score batch")
    speaker = SpeakerScorer()
    whisper = pipeline("automatic-speech-recognition", model=str(ROOT / "models/whisper-large-v3"),
                       torch_dtype=torch.float16, device="cuda:0")
    results = []
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        wavs = ([files[row["id"]] for row in batch] if files is not None else
                [audio_folder / (row["id"] + ".wav") for row in batch])
        inputs = [{"raw": load16(wav, 30), "sampling_rate": 16000} for wav in wavs]
        outputs = whisper(inputs, batch_size=8, generate_kwargs={"language": language, "task": "transcribe"})
        for row, wav, output in zip(batch, wavs, outputs, strict=True):
            results.append(dict(id=row["id"], speaker=row["spk"], emotion=row["emotion"], seed=row["seed"],
                                text=row["text"], ref=row["ref"], hypothesis=output["text"],
                                sim=speaker.similarity(wav, row["ref"]), cer=cer(row["text"], output["text"])))
    write(output_json, results)


def setup(work, runs, index):
    fit = runs / "b1_pitch_b4_20261129_PrIANM"
    branch = runs / "emo_f0_branchB_20261128"
    frame = branch / "b1_r32_frametag"
    rows = read(fit / "code/canonical48.json")
    if read(frame / "eval.json") != rows or len({r["id"] for r in rows}) != 48:
        raise ValueError("Case set changed")
    arms = dict(plain=frame / "gen/plain", tag_only=frame / "gen/N_label",
                original_plan=frame / "gen/N_plan", recording_plan=frame / "gen/N_oracle")
    for name in ("direct", "residual", "slopes", "label", "speaker"):
        arms[name] = fit / name / "audio/frame100_full"
    for name, model in (("capacity_tag", "b3_capacity_only"), ("contrast_tag", "b2_contrast")):
        if read(branch / model / "eval.json") != rows:
            raise ValueError(f"Case set changed for {name}")
        arms[name] = branch / model / "gen/N_label"
    name, audio = list(arms.items())[index]
    folder = work / name
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for row in rows:
        wav = audio / (row["id"] + ".wav")
        if not wav.is_file() or not Path(row["ref"]).is_file():
            raise ValueError(f"Missing reference or raw audio for {wav}")
        jobs.append(dict(src=str(wav), ref=row["ref"], seed=row["seed"], adjust=False,
                         out=str(folder / "seedvc" / wav.name)))
    write(folder / "jobs.json", jobs)
    write(folder / "measure.json", [])
    return fit, name, folder, audio, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "raw", "seedvc"))
    parser.add_argument("work", type=Path)
    parser.add_argument("index", type=int)
    args = parser.parse_args()
    fit, name, folder, audio, rows = setup(args.work, args.work.parent, args.index)
    if args.stage == "prepare":
        print(folder)
        return
    target = folder / (args.stage + ".json")
    if target.is_file() and [r["id"] for r in read(target)] == [r["id"] for r in rows]:
        return
    existing = fit / "listening_scores" / (name + ".json")
    if args.stage == "raw" and existing.is_file():
        scored = read(existing)
        if [(r["id"], r["speaker"]) for r in scored] != [(r["id"], r["spk"]) for r in rows]:
            raise ValueError(f"Cached cases changed in {existing}")
        write(target, [dict(item, ref=row["ref"], seed=row["seed"], text=row["text"])
                       for item, row in zip(scored, rows, strict=True)])
        return
    score(rows, audio if args.stage == "raw" else folder / "seedvc", target)


if __name__ == "__main__":
    main()
