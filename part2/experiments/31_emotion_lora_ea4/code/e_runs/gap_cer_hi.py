"""Hindi character error for the gap study (30 November 2026). The project scorer (emo_eval score.py) forces Whisper to English and its
normaliser keeps only Latin letters, so every Hindi clip scored 1.0. Here: whisper-large-v3 forced to Hindi (as the Part 2 metric does),
Unicode NFC, punctuation removed, spaces removed, character edit distance / reference length.
  python gap_cer_hi.py <work> <shard> <shards>   -> <work>/cer_hi/shard<k>.jsonl  (id, arm, seed, hyp, cer)
"""
import json
import sys
import unicodedata
from pathlib import Path

MODEL = "<ROOT>/models/whisper-large-v3"


def norm(s):
    s = unicodedata.normalize("NFC", s)
    return "".join(c for c in s if not unicodedata.category(c).startswith(("P", "Z", "S", "C")))


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    return edit(r, h) / max(1, len(r))


def main(work, shard, shards):
    import librosa
    import torch
    from transformers import pipeline

    from gap_gen import jobs

    assert cer("उनकी प्रगति, और!", "उनकी प्रगति और") == 0.0
    items, plans, todo = jobs(work)
    clips = [(it, arm, k, work / "gen" / arm / f"{it['id']}__s{k}.wav") for it, arm, k, _ in todo]
    clips += [(it, "plain", 0, Path(it["plain"])) for it in items] + [(it, "real", 0, Path(it["emotional"])) for it in items]
    clips = [c for n, c in enumerate(clips) if n % shards == shard]
    out = work / "cer_hi" / f"shard{shard}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["id"], r["arm"], r["seed"]) for r in map(json.loads, out.read_text().splitlines())} if out.is_file() else set()
    asr = pipeline("automatic-speech-recognition", model=MODEL, torch_dtype=torch.float16, device=0)
    with out.open("a", encoding="utf-8") as f:
        for n, (it, arm, k, path) in enumerate(clips, 1):
            if (it["id"], arm, k) in done or not path.is_file():
                continue
            y, _ = librosa.load(str(path), sr=16000, mono=True)
            hyp = asr({"raw": y, "sampling_rate": 16000}, generate_kwargs={"language": "hi", "task": "transcribe"})["text"]
            f.write(json.dumps(dict(id=it["id"], arm=arm, seed=k, hyp=hyp, cer=cer(it["text"], hyp)), ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"shard {shard}: {n}/{len(clips)}", flush=True)
    print(f"shard {shard} done", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
