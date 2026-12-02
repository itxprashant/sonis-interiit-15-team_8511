"""Joint B1 (a team member's emotion TTS, the Joint B1 package folder) on the listening items, "tag + predictor" mode
(team decision, 2026-11-30): the sentence's emotion tag from the Gemma-4-31B router (emotion_b1/work/tags.json) -> Joint B1
generate_from_text(mode="predicted") per bridge chunk; a "neutral" tag is rendered by plain OmniVoice (the package's
default, pipeline.py --neutral plain). Reference = the DENOISED enrollment (step 0) with the enrollment's exact transcript.
Chunks (<= 10 s, train/pilots/longform.split_text) are joined with the bridge's digital-silence pauses, so the usual
alignment + smooth join v4 apply afterwards. Seed per chunk = common.seed_for(key) + i (as the final pipeline).
    SHARD=b1_<k> python emotion_b1/b1_gen.py      (Joint env: t1_omnivoice_lora/jobs/env.sh; GPU)
Writes outputs/emotion_b1/audio/<safe key>__b1.wav and emotion_b1/results/<shard>.csv (tag, chunks, seconds).
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

B1 = Path(os.environ.get("B1_FOLDER", "${B1_FOLDER}"))
sys.path.insert(0, str(B1))
import pipeline as P  # noqa: E402  (sets the planner env vars and puts B1/assets on sys.path)

HERE = Path(__file__).resolve().parent
P2C = HERE.parent
OUT = P2C / "outputs" / "emotion_b1" / "audio"


def main():
    import numpy as np
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice
    from tracks import SR
    shard = os.environ["SHARD"]
    items = json.loads((HERE / "work" / f"{shard}.json").read_text())
    tags = json.loads((HERE / "work" / "tags.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    todo = [it for it in items if not (OUT / f"{it['safe']}__b1.wav").exists()]
    print(f"{shard}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    dev = "cuda:0"
    t0 = time.time()
    joint = P.configure(dev).load_export(B1 / "model.pt", device=dev).eval()
    plain = OmniVoice.from_pretrained(str(P.ASSETS / "omnivoice"), device_map=dev, dtype=torch.float16).eval()
    print(f"models loaded in {time.time() - t0:.0f} s", flush=True)
    res = HERE / "results" / f"{shard}.csv"
    new = not res.exists()
    fh = open(res, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, ["key", "id", "set", "tgt", "speaker", "tag", "intended", "n_chunks", "dur", "gen_s"])
    if new:
        w.writeheader()
    for it in todo:
        tag = tags[it["id"]]
        tg = time.time()
        parts = []
        for (chunk, pause), seed in zip(it["chunks"], it["seeds"]):
            if tag == "neutral":
                with torch.inference_mode(), torch.random.fork_rng(devices=[plain.device]):
                    torch.manual_seed(seed)
                    wav = plain.generate(text=chunk, language=it["tgt"], ref_audio=it["enroll_clean"],
                                         ref_text=it["enroll_text"])[0]
            else:
                wav = joint.generate_from_text(chunk, it["tgt"], tag, it["enroll_clean"], it["enroll_text"], seed,
                                               mode="predicted")
            parts.append(np.asarray(wav.cpu() if hasattr(wav, "cpu") else wav, dtype=np.float32).squeeze())
            if pause > 0:
                parts.append(np.zeros(int(round(pause * SR)), dtype=np.float32))
        y = np.concatenate(parts)
        sf.write(OUT / f"{it['safe']}__b1.wav", y, SR, subtype="PCM_16")
        w.writerow(dict(key=it["key"], id=it["id"], set=it["set"], tgt=it["tgt"], speaker=it["speaker"], tag=tag,
                        intended=it["intended"], n_chunks=len(it["chunks"]), dur=round(len(y) / SR, 2),
                        gen_s=round(time.time() - tg, 1)))
        fh.flush()
    fh.close()
    print(f"{shard} done: {len(todo)} items in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
