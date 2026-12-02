"""The bridge: Part 3's spoken text delivered to the voice system (OmniVoice) the way the prosody study found best ("B").

    wav, info = bridge.speak(model, text, prompt_wav, prompt_text, lang)        # one reply -> one waveform
    info = bridge.dry_run(text, lang)                                           # the plan only: no model, no audio

``text`` is the spoken string, a ``text.Reply``, or the span renderer's trace (``render.render(..., trace=trace)``), which adds
the protected groups and the glued endings. The bridge never changes a spoken word; it changes where the voice system is called,
what is held between the calls, how long each phrase is, the guidance and (for a slow prompt) the prompt's own pauses.

ON by default. ``RIME_BRIDGE=0`` (or ``off``) switches it off; ``enabled=`` overrides both. Off, ``speak`` is exactly one
``model.generate`` call on the plain text, as before. See ``frontend/bridge/README.md``.
"""
from __future__ import annotations

import os
import time

from frontend.bridge import plan as P
from frontend.bridge import text as T
from frontend.bridge.arrangement import (
    ARRANGEMENTS,
    BY_LANGUAGE,
    Arrangement,
    choose,
    voice_type,
)
from frontend.bridge.text import as_reply

ENABLED = True                                      # the default; env RIME_BRIDGE overrides it, ``enabled=`` overrides both
_OFF = {"0", "off", "false", "no", ""}

__all__ = ["ARRANGEMENTS", "BY_LANGUAGE", "ENABLED", "as_reply", "choose", "dry_run", "is_enabled", "speak"]


def is_enabled(enabled: bool | None = None) -> bool:
    """``enabled`` when given, else env ``RIME_BRIDGE`` (``0``, ``off``, ``false``, ``no`` or empty = off), else ``ENABLED``."""
    if enabled is not None:
        return bool(enabled)
    env = os.environ.get("RIME_BRIDGE")
    return ENABLED if env is None else env.strip().lower() not in _OFF


def _language(lang: str) -> str:
    return (lang or "")[:2]


def _arrangement(name: str | Arrangement) -> Arrangement:
    return name if isinstance(name, Arrangement) else ARRANGEMENTS[name]


def _plan(reply: T.Reply, arr: Arrangement) -> list[P.Phrase]:
    return P.phrases(reply, arr.lang, floor_rate=arr.floor_rate, code_floor=arr.code_floor)


def _cuts(reply: T.Reply, plan: list[P.Phrase]) -> list[dict]:
    return [{"after_word": p.words[1], "mark": p.end_mark, "pause_s": p.pause_after_s} for p in plan[:-1]]


def dry_run(text, lang: str, arrangement: str | Arrangement | None = None, kind: str = "fast") -> dict:
    """What the bridge would do to ``text``, with no model: the arrangement (``kind`` "fast" or "slow" picks the language's, unless
    ``arrangement`` names one), the phrases and the cuts. Raises when the language has no arrangement."""
    lang, reply = _language(lang), as_reply(text)
    arr = _arrangement(arrangement or BY_LANGUAGE[lang][kind])
    plan = _plan(reply, arr)
    return {"enabled": True, "arrangement": arr.name, "voice_type": voice_type(0.0 if kind == "fast" else 1.0), "lang": lang, "phrases": len(plan),
                "cuts": _cuts(reply, plan), "sentences": len(P.sentences(plan)), "unlocated_groups": reply.unlocated, "calls": []}


def speak(model, text, prompt_wav, prompt_text: str, lang: str, *, enabled: bool | None = None, seed: int | None = None, voice=None,
          arrangement: str | Arrangement | None = None, on_call=None):
    """One reply -> (waveform float32 at ``model.sampling_rate``, info).

    ``prompt_wav``: a path, or ``(waveform, sample_rate)``; ``prompt_text``: its transcript; ``lang``: "hi" / "ta" (or a pair,
    "hi-en"); ``text``: see the module doc. ``seed``: the torch seed of the clip (default: derived from the text, seed 4). ``voice``:
    a prepared ``prompt.Voice`` (default: one per model and prompt, kept for the process). ``arrangement``: force one of
    ``ARRANGEMENTS`` instead of the one the prompt's speed picks. ``on_call(k, raw)``: called with each call's raw audio as it is
    made (sentence k is ready after its call: first audio ~ the first call).

    Disabled (``RIME_BRIDGE=0``, ``enabled=False``) or a language with no arrangement: exactly one ``model.generate`` call on the
    plain text. ``info``: enabled, arrangement, voice_type, seconds_per_weight, phrases, cuts, calls (per call: phrases, frames,
    generation_seconds, unspoken), first_audio_seconds, generation_seconds, fallback, calibration_seconds."""
    lang, reply = _language(lang), as_reply(text)
    plain = text if isinstance(text, str) else text.get("output") if hasattr(text, "get") and isinstance(text.get("output"), str) else reply.text(joined=False)
    on = is_enabled(enabled)
    if not on or lang not in BY_LANGUAGE:
        if seed is not None:
            import torch
            torch.manual_seed(seed)
        t0 = time.monotonic()
        wav = model.generate(text=plain, language=lang, ref_audio=_ref_audio(prompt_wav), ref_text=prompt_text)[0]
        dt = round(time.monotonic() - t0, 4)
        return wav, {"enabled": on, "arrangement": None, "reason": "off" if not on else f"no arrangement for {lang!r}",
                         "lang": lang, "calls": [{"phrases": None, "generation_seconds": dt}], "first_audio_seconds": dt, "generation_seconds": dt}
    import numpy as np

    from frontend.bridge import generate as G
    from frontend.bridge.prompt import seed_for, voice_for
    t0 = time.monotonic()
    voice = voice or voice_for(model, prompt_wav, prompt_text, lang)
    arr = _arrangement(arrangement or choose(voice.seconds_per_weight, lang))
    phrases = _plan(reply, arr)
    seed = seed_for("clip", lang, reply.text()) if seed is None else seed
    cal0 = voice.calibration_seconds
    wav, calls, fallback = G.run(model, voice, phrases, arr, lang, seed=seed, on_call=on_call)
    total = time.monotonic() - t0
    info = {"enabled": True, "arrangement": arr.name, "voice_type": voice_type(voice.seconds_per_weight), "seconds_per_weight": round(voice.seconds_per_weight, 5),
                "lang": lang, "seed": seed, "phrases": len(phrases), "sentences": len(P.sentences(phrases)), "cuts": _cuts(reply, phrases), "calls": calls,
                "first_audio_seconds": calls[0]["generation_seconds"], "generation_seconds": round(sum(c["generation_seconds"] for c in calls), 4),
                "total_seconds": round(total, 4), "calibration_seconds": round(voice.calibration_seconds - cal0, 4),
                "fallback": fallback, "unlocated_groups": reply.unlocated, "audio_seconds": round(len(wav) / int(model.sampling_rate), 3)}
    return np.asarray(wav, dtype=np.float32), info


def _ref_audio(prompt_wav):
    """OmniVoice takes a str path or a (torch tensor, sample rate) pair: convert a Path or a (numpy array, rate) pair."""
    from pathlib import Path
    if isinstance(prompt_wav, Path):
        return str(prompt_wav)
    if isinstance(prompt_wav, tuple):
        wav, sr = prompt_wav
        if not hasattr(wav, "dim"):
            import numpy as np
            import torch
            wav = torch.from_numpy(np.asarray(wav, dtype=np.float32))
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        return wav, int(sr)
    return prompt_wav
