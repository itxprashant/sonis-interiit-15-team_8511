"""CREMA-D benchmark with the same 48 targets and genuine emotion-matched enrollments."""
import argparse
import json
import wave
from collections import Counter
from pathlib import Path

from b_enroll_seed_score import read, write


BRANCH = "emo_f0_branchB_20261128"
FIT = "b1_pitch_b4_20261129_PrIANM"
B1 = "b1_r32_frametag"
TAG_MODELS = {"tag_only": B1, "capacity_tag": "b3_capacity_only", "contrast_tag": "b2_contrast"}
ARMS = ("plain", *TAG_MODELS, "original_plan", "direct", "residual", "slopes", "label", "speaker")


def prompt_texts(rows):
    texts = {}
    for row in rows:
        for path_field, text_field in (("emotional", "text"), ("ref", "ref_text")):
            sentence = Path(row[path_field]).stem.split("_")[1]
            text = row[text_field]
            if texts.setdefault(sentence, text) != text:
                raise ValueError(f"Inconsistent transcript for CREMA-D sentence {sentence}")
    return texts


def emotional_prompt(base, speaker, preferred, forbidden, emotion, texts):
    alternatives = sorted(set(texts) - {preferred, forbidden}, key=lambda s: (abs(len(texts[s]) - len(texts[preferred])), s))
    for sentence in (preferred, *alternatives):
        for intensity in ("XX", "MD", "LO", "HI"):
            for collection in ("crema", "crema_af"):
                path = base / collection / "wav" / f"{speaker}_{sentence}_{emotion}_{intensity}.wav"
                if path.is_file():
                    return path, texts[sentence]
    raise ValueError(f"No independent {emotion} enrollment for speaker {speaker} and sentence {forbidden}")


def prepare(work):
    rows = read(work.parent / BRANCH / B1 / "eval.json")
    if rows != read(work.parent / FIT / "code/canonical48.json"):
        raise ValueError("Unexpected canonical panel")
    if len({r["id"] for r in rows}) != 48 or Counter(r["emotion"] for r in rows) != {"happy": 24, "angry": 24}:
        raise ValueError("Expected 24 happy and 24 angry cases")
    texts = prompt_texts(rows)
    cases = []
    for row in rows:
        neutral = Path(row["ref"])
        speaker, line, emotion, intensity = neutral.stem.split("_")
        target = Path(row["emotional"])
        code = {"happy": "HAP", "angry": "ANG"}[row["emotion"]]
        if (row["spk"] != "crema_" + speaker or (emotion, intensity) != ("NEU", "XX")
                or target.stem.split("_")[:3] != [speaker, row["id"].split("_")[2], code]
                or target.stem.split("_")[1] == line or row["text"].casefold() == row["ref_text"].casefold()):
            raise ValueError(f"Unmatched speaker, transcript or emotion for {row['id']}")
        ref, ref_text = emotional_prompt(neutral.parents[2], speaker, line, target.stem.split("_")[1], code, texts)
        if ref.resolve() == target.resolve() or ref_text.casefold() == row["text"].casefold():
            raise ValueError(f"No independent enrollment for {row['id']}")
        with wave.open(str(ref)) as audio:
            if not 0.25 <= audio.getnframes() / audio.getframerate() <= 30:
                raise ValueError(f"Invalid enrollment duration: {ref}")
        case = {k: row[k] for k in ("id", "spk", "emotion", "text", "lang", "seed")}
        cases.append(dict(case, ref=str(ref), ref_text=ref_text, neutral_ref=str(neutral),
                          neutral_ref_text=row["ref_text"], ref_text_matched=ref_text == row["ref_text"]))
    write(work / "manifest.json", cases)
    write(work / "pitch_inputs.json", sorted({r["ref"] for r in cases}))
    print(len(cases), "verified prompts and targets;", len({r["spk"] for r in cases}), "voices;",
          sum(r["ref_text_matched"] for r in cases), "prompt transcripts match across strata")


def render(work, name, rows, folder):
    import numpy as np
    import soundfile as sf
    import torch
    from adapter import model
    from control3c import Control
    from frame_tts3 import EMOTIONS
    from peft import PeftModel
    from plan_frames import build_plan
    from tracks import SR

    raw = folder / "audio"
    raw.mkdir(exist_ok=True)
    net = model().eval()
    ctl = None
    plans = {}
    if name != "plain":
        weights = work.parent / BRANCH / TAG_MODELS.get(name, B1) / "adapter_J3"
        net.llm = PeftModel.from_pretrained(net.llm, weights).eval()
        ctl = Control(net.config.llm_config.hidden_size).to(net.device).eval()
        ctl.load_state_dict(torch.load(weights / "condition.pt", map_location=net.device, weights_only=True))
        ctl.attach(net)
        if name not in TAG_MODELS:
            plans = read(work / "plans" / (name + ".json"))
    jobs = []
    for row in rows:
        path = raw / (row["id"] + ".wav")
        jobs.append(dict(src=str(path), ref=row["ref"], seed=row["seed"], adjust=False,
                         out=str(folder / "seedvc" / path.name)))
        if ctl is not None:
            ctl.provider = ctl.curve = None
            ctl.emotion = EMOTIONS.index(row["emotion"])
            if plans:
                entry = plans[row["id"]]
                centre, db, tilt = entry["actual_enrollment"]
                ctl.provider = lambda n: build_plan(entry, "plan", "plan", n, centre, (db, tilt))
        if not path.is_file():
            torch.manual_seed(row["seed"])
            with torch.inference_mode():
                out = net.generate(text=row["text"], language=row["lang"], ref_text=row["ref_text"], ref_audio=row["ref"])[0]
            y = np.asarray(out, dtype=np.float32).reshape(-1)
            if len(y) < SR // 5 or not np.isfinite(y).all() or np.max(np.abs(y)) == 0:
                raise ValueError(f"Invalid waveform for {row['id']}")
            if plans and (not ctl.curve or ctl.curve.pitch is None or ctl.curve.loud is None):
                raise ValueError(f"Plan missing for {row['id']}")
            temp = path.with_suffix(".part.wav")
            sf.write(temp, y, SR, subtype="PCM_16")
            temp.replace(path)
        info = sf.info(path)
        if info.frames < SR // 5 or info.samplerate != SR or info.channels != 1:
            raise ValueError(f"Invalid saved audio: {path}")
    write(folder / "jobs.json", jobs)
    write(folder / "measure.json", [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "render", "raw", "seedvc"))
    parser.add_argument("work", type=Path)
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    if args.stage == "prepare":
        return prepare(args.work)
    arm = ARMS[args.index]
    folder = args.work / arm
    folder.mkdir(exist_ok=True)
    rows = read(args.work / "manifest.json")
    if args.stage == "render":
        render(args.work, arm, rows, folder)
        return
    from b_enroll_seed_score import score
    dest = folder / (args.stage + ".json")
    if not dest.exists():
        score(rows, folder / ("audio" if args.stage == "raw" else "seedvc"), dest)


if __name__ == "__main__":
    main()
