"""Cut joined prompts (team decision, 2026-11-30: "shorten it as we were doing before blend"): the round-1 recipe of
part2_cascade/train/eval/eval_indicf5.py (the team's design 2026-11-01), applied to the final system's prompts.

Joined prompt = enrollment part + 0.3 s + converted-native part, EACH part <= 7.5 s (so <= 15.3 s; the uncut joined
prompt was 17-32 s, over OmniVoice's 20 s warning). A part already <= 7.5 s stays whole with its dataset transcript; a
longer one is cut at the last word that ends <= 7.5 s (whisper-large-v3 word timestamps, language forced; cut half-way
into the following pause) and its text is Whisper's words up to the cut. Native part = the converted donor clips joined
with 0.3 s gaps (as the uncut prompt), then cut the same way.

    EVALSET=dev24 python train/pilots/joined_prompt.py [pset]   (GPU) -> outputs/<EVALSET>/psets/<pset>/cut_prompts/
joined_prompt(it, pset) -> (wav path, text) for an item (enroll, tgt).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import ROOT  # noqa: E402

PART_MAX = 7.5
SR = 24000
GAP = np.zeros(int(0.3 * SR), dtype=np.float32)
WLANG = {"hi": "hi", "ta": "ta", "en": "en", "bho": "hi"}
ES = os.environ.get("EVALSET", "dev24")


def pdir(pset):
    return ROOT / "outputs" / ES / "psets" / pset


class Words:
    """whisper-large-v3 word timestamps (language forced), on 24 kHz audio resampled to 16 kHz (as round 1)."""

    def __init__(self):
        import torch
        from transformers import pipeline
        from common import MODELS
        self.asr = pipeline("automatic-speech-recognition", model=str(MODELS / "whisper-large-v3"),
                            dtype=torch.float16, device="cuda")

    def __call__(self, wav, lang):
        import librosa
        x = librosa.resample(wav, orig_sr=SR, target_sr=16000)
        out = self.asr({"raw": x, "sampling_rate": 16000}, return_timestamps="word",
                       generate_kwargs={"language": WLANG.get(lang, lang), "task": "transcribe"})
        return [(c["text"], c["timestamp"][0], c["timestamp"][1]) for c in out["chunks"]]


def cut_part(wav, text, lang, words, log):
    """(audio <= PART_MAX s, its text, info): round 1's cut_part, unchanged."""
    if len(wav) / SR <= PART_MAX:
        return wav, text, {"cut": False, "sec": round(len(wav) / SR, 2)}
    ws = words(wav, lang)
    keep = [w for w in ws if w[2] is not None and w[2] <= PART_MAX]
    if not keep:
        raise RuntimeError(f"no word ends <= {PART_MAX} s ({log}); words: {ws[:5]}")
    end = keep[-1][2]
    nxt = ws[len(keep)][1] if len(keep) < len(ws) and ws[len(keep)][1] is not None else end
    t = min(PART_MAX, (end + max(nxt, end)) / 2)
    asr_text = "".join(w[0] for w in keep).strip()
    return wav[: int(t * SR)], asr_text, {"cut": True, "sec": round(t, 2), "words_kept": len(keep),
                                         "words_total": len(ws), "asr_text": asr_text}


def build(pset="ours_new_nn"):
    from common import load24
    d = pdir(pset)
    plan = json.loads((d / "plan.json").read_text())
    out = d / "cut_prompts"
    out.mkdir(exist_ok=True)
    words, done, refs = Words(), {}, {}
    for key, p in plan.items():
        tgt = key.rsplit("_", 1)[1]
        elang = Path(p["enroll"]).stem.split("_")[0]          # dev-set enrollee ids start with their language
        if p["enroll"] not in done:
            done[p["enroll"]] = cut_part(load24(p["enroll"]), p["enroll_text"], elang, words, p["enroll"])
        e_wav, e_text, e_info = done[p["enroll"]]
        parts = []
        for x in p["converted"]:
            parts += [load24(x), GAP]
        n_wav, n_text, n_info = cut_part(np.concatenate(parts[:-1]), " ".join(t.strip() for t in p["texts"]), tgt,
                                         words, key)
        f = out / f"{key}.wav"
        sf.write(f, np.concatenate([e_wav, GAP, n_wav]), SR, subtype="PCM_16")
        refs[key] = {"ref": str(f), "ref_text": f"{e_text} {n_text}", "sec": round(sf.info(str(f)).duration, 2),
                     "enroll": e_info, "native": n_info}
    (out / "refs.json").write_text(json.dumps(refs, ensure_ascii=False, indent=1))
    secs = [r["sec"] for r in refs.values()]
    print(f"{pset}: {len(refs)} cut prompts, {min(secs):.1f}-{max(secs):.1f} s (median {np.median(secs):.1f}); "
          f"enrollment cut in {sum(r['enroll']['cut'] for r in refs.values())}, native cut in "
          f"{sum(r['native']['cut'] for r in refs.values())}")


_cache = {}


def joined_prompt(it, pset="ours_new_nn"):
    if pset not in _cache:
        _cache[pset] = json.loads((pdir(pset) / "cut_prompts" / "refs.json").read_text())
    r = _cache[pset][f"{Path(it['enroll']).stem}_{it['tgt']}"]
    return r["ref"], r["ref_text"]


if __name__ == "__main__":
    build(*(sys.argv[1:] or ["ours_new_nn"]))
