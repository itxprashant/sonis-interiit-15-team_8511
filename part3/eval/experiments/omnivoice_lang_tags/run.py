"""Synthesise variants.rows() x {plain, wrap, switch} with OmniVoice (CPU is fine for this size) and write the listening page.

  python -m eval.experiments.omnivoice_lang_tags.run --voice member_k=<dir with enroll.wav + enroll.txt> [--limit N]

Voices: "default" = the eval's FLEURS ref_hi / ref_ta (per pair); each --voice name=dir adds one voice cloned for both pairs.

Same settings as eval/runner/audio.py (ref voice per pair, language=hi/ta, seed 0 per clip) except dtype (float32 on CPU).
Duration is pinned: the estimator sees the text with the tags removed, so the three variants of a reply get the same length
and the tags are the only difference. Outputs: outputs/omnivoice_lang_tags/{wav/,clips.json,index.html}.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np

from shared.paths import MODELS, REF_VOICES, outputs_for

from .page import write_page
from .variants import rows

MODES = ("plain", "wrap", "switch")
LANG = {"hi-en": "hi", "ta-en": "ta"}
_SWITCH = re.compile(r"<\|lang_start\|>(?:en|hi|ta)<\|lang_end\|>")
_TAG = re.compile(r"<\|lang_(?:start|end)\|>")
OUT = outputs_for("omnivoice_lang_tags")


def untag(text, mode):
    return _TAG.sub("", _SWITCH.sub("", text) if mode == "switch" else text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODELS / "omnivoice"))
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (smoke)")
    ap.add_argument("--voice", action="append", default=[], help="name=dir holding enroll.wav and enroll.txt")
    a = ap.parse_args()
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice

    torch.set_num_threads(max(1, torch.get_num_threads()))
    model = OmniVoice.from_pretrained(a.model, device_map="cpu", dtype=torch.float32)
    tok = model.text_tokenizer
    special = {t: tok.convert_tokens_to_ids(t) for t in ("<|lang_start|>", "<|lang_end|>")}
    print("tag ids:", special, "| single tokens:", [len(tok(t, add_special_tokens=False).input_ids) for t in special])

    state = {"mode": "plain"}
    est = model._estimate_target_tokens
    model._estimate_target_tokens = lambda text, *r, **k: est(untag(text, state["mode"]), *r, **k)

    def load(wav, txt):
        y, sr = sf.read(wav, dtype="float32", always_2d=True)
        return (torch.from_numpy(np.ascontiguousarray(y.mean(axis=1)))[None, :], sr), txt.read_text(encoding="utf-8").strip()
    voices = {"default": {p: load(REF_VOICES / f"ref_{l}.wav", REF_VOICES / f"ref_{l}.txt") for p, l in LANG.items()}}
    for v in a.voice:
        name, d = v.split("=", 1); d = Path(d)
        ref = load(d / "enroll.wav", d / "enroll.txt"); voices[name] = {p: ref for p in LANG}

    (OUT / "wav").mkdir(parents=True, exist_ok=True)
    done = json.loads((OUT / "clips.json").read_text()) if (OUT / "clips.json").exists() else {}
    rs = rows()[: a.limit] if a.limit else rows()
    write_page(rs, done, list(voices), OUT)
    for i, r in enumerate(rs):
        for voice, m in [(v, m) for v in voices for m in MODES]:
            key = f"{r['id'].replace(':', '_')}__{voice}__{m}"
            if key in done: continue
            state["mode"] = m
            (w, sr), ref_text = voices[voice][r["pair"]]
            torch.manual_seed(0); random.seed(0); np.random.seed(0); t0 = time.time()
            audio = model.generate(text=[r[m]], language=LANG[r["pair"]], ref_audio=[(w, sr)], ref_text=[ref_text])[0]
            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
            sf.write(OUT / "wav" / f"{key}.wav", audio, int(model.sampling_rate))
            done[key] = {"id": r["id"], "voice": voice, "mode": m, "dur": round(audio.size / model.sampling_rate, 2), "secs": round(time.time() - t0, 1)}
            (OUT / "clips.json").write_text(json.dumps(done, ensure_ascii=False, sort_keys=True, indent=1))
            print(f"[{i + 1}/{len(rs)}] {key}: {done[key]['dur']}s audio in {done[key]['secs']}s", flush=True)
            write_page(rs, done, list(voices), OUT)


if __name__ == "__main__":
    main()
