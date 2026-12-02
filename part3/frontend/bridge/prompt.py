"""The voice prompt: how fast it speaks, its own pause, and the tightened copy of it.

OmniVoice fixes a reply's length before it speaks, from a character rule: every character of the target and of the prompt's
transcript has a weight, the prompt says how many frames one unit of weight takes, and the reply gets its weight times that. So a
prompt's **seconds per unit of weight** is how the voice paces every reply:

    fast prompt   < 0.070   short on time: rushed, a dropped word
    slow prompt   >= 0.070  long pauses in the prompt are copied into the reply

``seconds_per_weight`` measures it from the prompt after the package's own trimming. ``tighten`` cuts every pause inside a prompt
to 0.10 s without touching its speech or its transcript. ``own_pause`` finds, in replies the model wrote freely under a prompt,
the silence the voice itself would put between phrases (a held silence is made of it).

Everything that needs torch or the package imports it inside the function; the arithmetic is plain python.
"""
from __future__ import annotations

import hashlib
import json
import time
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from frontend.bridge import audio as A
from shared.paths import BRIDGE
from shared.rng import rng_for

WEIGHT = {"latin": 1.0, "indic": 1.8, "punctuation": 0.5, "space": 0.2, "digit": 3.5, "mark": 0.0}     # omnivoice.utils.duration.RuleDurationEstimator
TIGHT_CAP_S = 0.100             # a pause inside the tightened prompt keeps this much of itself
MIN_OWN = 3                     # frames: the shortest pause of the model's own that a hold may be made of
HELD_DB = 35.0                  # a frame counts as silent this far under the clip's speech level
CALIBRATION = BRIDGE / "data" / "calibration.json"


# ------------------------------------------------------------------------------------------------------- length rule
def char_weight(c: str) -> float:
    code = ord(c)
    if 65 <= code <= 90 or 97 <= code <= 122:
        return WEIGHT["latin"]
    if code == 32:
        return WEIGHT["space"]
    cat = unicodedata.category(c)
    if cat.startswith("M"):
        return WEIGHT["mark"]                       # vowel signs and the virama
    if cat.startswith(("P", "S")):
        return WEIGHT["punctuation"]
    if cat.startswith("Z"):
        return WEIGHT["space"]
    if cat.startswith("N"):
        return WEIGHT["digit"]
    if code <= 0x02AF:
        return WEIGHT["latin"]
    if 0x0900 <= code <= 0x0DFF:                    # Devanagari ... Sinhala
        return WEIGHT["indic"]
    raise NotImplementedError(f"no weight restated for U+{code:04X}")


def text_weight(text: str) -> float:
    return sum(char_weight(c) for c in text)


def seconds_per_weight(ref_text: str, ref_frames: int, frame_rate: float = 25.0) -> float:
    """Seconds one unit of text weight takes under a prompt: its length after the package's trimming (``ref_frames`` frames of
    its audio tokens) over the weight of its transcript (``prompt.ref_text``, with the package's closing mark)."""
    weight = text_weight(ref_text)
    if ref_frames <= 0 or weight <= 0:
        raise ValueError("a prompt needs audio and a transcript")
    return ref_frames / frame_rate / weight


def seed_for(*parts: str) -> int:
    """A torch seed for a named thing, through ``rng_for`` (seed 4)."""
    return rng_for("bridge", *parts).getrandbits(31)


# --------------------------------------------------------------------------------------------------------- tighten
def tighten(wave: np.ndarray, rate: int, cap_s: float = TIGHT_CAP_S, fade_s: float = 0.005, floor_db: float = A.FLOOR_DB):
    """A clip with its own pauses cut short: every silence inside the clip, touching neither end, that is longer than ``cap_s``
    keeps ``cap_s`` of itself, half from each side; the two sides of a cut are faded over ``fade_s``. Speech samples are neither
    changed nor reordered.

    -> (waveform, [(start, end)] of every silence that was cut, in seconds of the original)."""
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    total, pieces, cuts, at = wave.size / rate, [], [], 0
    for start, end in A.silences(wave, rate, floor_db, min_s=cap_s):
        if start <= 0.0 or end >= total - 1e-9 or end - start <= cap_s + 1e-9:
            continue
        a, b = int(round((start + cap_s / 2) * rate)), int(round((end - cap_s / 2) * rate))  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept
        if b <= a:
            continue
        pieces.append(wave[at:a].copy())
        cuts.append((start, end))
        at = b
    pieces.append(wave[at:].copy())
    n = int(round(fade_s * rate))  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept
    for k, piece in enumerate(pieces):
        m = min(n, piece.size // 2)
        if m > 0 and k:
            piece[:m] *= np.linspace(0.0, 1.0, m, dtype=np.float32)
        if m > 0 and k < len(pieces) - 1:
            piece[-m:] *= np.linspace(1.0, 0.0, m, dtype=np.float32)
    return np.concatenate(pieces), cuts


# ----------------------------------------------------------------------------------------------------------- own pause
def silent_frames(raw: np.ndarray, rate: int, hop: int, floor_db: float = HELD_DB) -> np.ndarray:
    """Per codec frame: is its level at least ``floor_db`` under the clip's speech level?"""
    raw = np.asarray(raw, dtype=np.float64).reshape(-1)
    n = raw.size // hop
    power = (raw[:n * hop].reshape(n, hop) ** 2).mean(axis=1)
    return 10 * np.log10(np.maximum(power, 1e-12)) <= A.speech_level(A.frame_db(raw, rate)) - floor_db


def silent_runs(quiet: np.ndarray) -> list[tuple[int, int]]:
    """[(first frame, end)] of every run of silent frames."""
    runs, k = [], 0
    while k < quiet.size:
        if not quiet[k]:
            k += 1
            continue
        j = k
        while j < quiet.size and quiet[j]:
            j += 1
        runs.append((k, j))
        k = j
    return runs


def own_pause(clips: Sequence[tuple[str, np.ndarray, np.ndarray, int]], hop: int) -> dict:
    """A pause the model itself wrote: over ``clips`` ((id, token grid (C, T), waveform before post-processing, sampling rate) of
    replies generated freely under one prompt), the longest run of silent frames that touches neither end of its clip, without
    its first and its last frame. When no clip pauses inside its speech for ``MIN_OWN`` frames beyond those two, the longest silent
    run at a clip's end is taken (``inside`` False); and when a voice has no silence that long anywhere, its longest silent run as
    it stands (``trimmed`` False).

    -> dict(id, frames=[first, end), inside, trimmed, columns=(C, n) array)"""
    best = None
    for inside, trim in ((True, 1), (False, 1), (None, 0)):
        for cid, tokens, raw, rate in clips:
            quiet = silent_frames(raw, rate, hop)[:tokens.shape[1]]
            for a, b in silent_runs(quiet):
                within = a > 0 and b < quiet.size
                if inside is not None and within != inside:
                    continue
                a, b = a + trim, b - trim
                if b - a >= (MIN_OWN if trim else 1) and (best is None or b - a > best["frames"][1] - best["frames"][0]):
                    best = {"id": cid, "frames": [int(a), int(b)], "inside": bool(within), "trimmed": bool(trim), "columns": np.asarray(tokens[:, a:b]).copy()}
        if best is not None:
            return best
    raise ValueError("no calibration clip of this voice has a silent frame to make a hold of")


def calibration_texts(lang: str) -> list[str]:
    """The neutral replies a voice is calibrated on (no facts; ``data/calibration.json``)."""
    return json.loads(CALIBRATION.read_text(encoding="utf-8"))[lang]


# ------------------------------------------------------------------------------------------------------------- Voice
def _waveform(model, prompt_wav) -> tuple[np.ndarray, int]:
    """The prompt audio as the package reads it: mono float32 (1, T) at the model's rate."""
    import torch
    sr = int(model.sampling_rate)
    if isinstance(prompt_wav, (str, Path)):
        from omnivoice.utils.audio import load_audio
        return load_audio(str(prompt_wav), sr), sr
    wave, rate = prompt_wav
    wave = wave.cpu().numpy() if isinstance(wave, torch.Tensor) else np.asarray(wave)
    wave = wave[np.newaxis, :] if wave.ndim == 1 else wave
    wave = np.mean(wave, axis=0, keepdims=True) if wave.shape[0] > 1 else wave
    if rate != sr:
        import torchaudio
        wave = torchaudio.functional.resample(torch.from_numpy(wave), orig_freq=rate, new_freq=sr).numpy()
    return np.ascontiguousarray(wave, dtype=np.float32), sr


def voice_key(prompt_wav, prompt_text: str, lang: str) -> str:
    """A name for one voice: the digest of its audio, its transcript and its language."""
    h = hashlib.sha256()
    if isinstance(prompt_wav, (str, Path)):
        h.update(Path(prompt_wav).read_bytes())
    else:
        w = prompt_wav[0]
        h.update(np.ascontiguousarray(w.cpu().numpy() if hasattr(w, "cpu") else np.asarray(w), dtype="<f4").tobytes())
        h.update(str(prompt_wav[1]).encode())
    h.update(f"|{prompt_text}|{lang}".encode())
    return h.hexdigest()[:16]


class Voice:
    """One voice, prepared once: its prompt as served, its speed, and (when an arrangement asks) the tightened prompt and the
    pause the model writes under a prompt. Calibration is generation (eight short replies a prompt), done at first use."""

    def __init__(self, model, prompt_wav, prompt_text: str, lang: str):
        self.model, self.lang, self.prompt_wav, self.prompt_text = model, lang, prompt_wav, prompt_text
        self.key = voice_key(prompt_wav, prompt_text, lang)
        self.frame_rate = float(model.audio_tokenizer.config.frame_rate)
        self.served = model.create_voice_clone_prompt(ref_audio=str(prompt_wav) if isinstance(prompt_wav, Path) else prompt_wav, ref_text=prompt_text)
        self.seconds_per_weight = seconds_per_weight(self.served.ref_text, int(self.served.ref_audio_tokens.size(-1)), self.frame_rate)
        self._tight, self._pauses, self.calibration_seconds = None, {}, 0.0

    def prompt(self, tight: bool = False):
        """The prompt as served, or with every pause in its audio cut to ``TIGHT_CAP_S`` (same transcript)."""
        if not tight:
            return self.served
        if self._tight is None:
            import torch
            wave, sr = _waveform(self.model, self.prompt_wav)
            cut, _ = tighten(wave[0], sr)
            self._tight = self.model.create_voice_clone_prompt(ref_audio=(torch.from_numpy(cut[np.newaxis, :].copy()), sr), ref_text=self.prompt_text)
        return self._tight

    def pause(self, tight: bool = False):
        """(C, n) token columns of a pause the model wrote under this voice's prompt (``own_pause``); the codec's own digital
        silence when no calibration clip has a silent frame."""
        import torch

        from frontend.bridge import generate as G
        if tight not in self._pauses:
            t0 = time.monotonic()
            prompt, hop, cfg = self.prompt(tight), int(self.model.audio_tokenizer.config.hop_length), G.default_config()
            clips = []
            for k, text in enumerate(calibration_texts(self.lang)):
                torch.manual_seed(seed_for("calibration", self.key, str(tight), str(k)))
                tokens, raw = G.free_call(self.model, text, self.lang, prompt, cfg)
                clips.append((f"cal{k}", tokens.numpy(), raw, int(self.model.sampling_rate)))
            try:
                self._pauses[tight] = torch.from_numpy(own_pause(clips, hop)["columns"].astype(np.int64))
            except ValueError:
                self._pauses[tight] = G.silence_tokens(self.model)
            self.calibration_seconds += time.monotonic() - t0
        return self._pauses[tight]


_VOICES: dict = {}


def voice_for(model, prompt_wav, prompt_text: str, lang: str) -> Voice:
    """The prepared ``Voice`` of a model and prompt (kept for the process, so calibration runs once per voice)."""
    key = (id(model), voice_key(prompt_wav, prompt_text, lang))
    if key not in _VOICES:
        _VOICES[key] = Voice(model, prompt_wav, prompt_text, lang)
    return _VOICES[key]
