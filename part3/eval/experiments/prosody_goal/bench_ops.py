"""E1 defect-bench operators: pure functions on (float32 mono wave, sample rate) that return ``(edited, record)``.

Every record says exactly where and by how much the clip was changed (sample indices and seconds), so a damaged clip and its
dose-0 twin can be rebuilt and audited. Dose 0 of each operator runs the *same* code path as the damaged clip (same crossfades,
same WSOLA, same WORLD analysis/resynthesis) so processing artefacts cancel in the paired comparison.

Silence finding, speech level and the floor are the study's (``prosody_research.acoustics``), not forked. Pitch engine: WORLD
(pyworld, dio + stonemask, cheaptrick, d4c); there is no PSOLA fallback, a missing pyworld raises.

``word_times`` rows: ``{word, start, end, lang, mark_after, group}`` (seconds; ``mark_after`` "none"/""/None when unmarked, else
the mark; ``group`` an id for a protected number/code, else None).
"""
from __future__ import annotations

import itertools
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from eval.experiments.prosody_research.acoustics import (
    FLOOR_DB,
    boundary_gaps,
    silences,
)
from shared.rng import rng_for

XFADE_S = 0.010                  # raised-cosine crossfade at every splice
MIN_CUT_GAP_S = 0.250            # D3 eligibility
COMMA_MARKS = {",", "comma", "minor"}
WORLD_PERIOD_MS = 5.0
F0_FLOOR, F0_CEIL = 60.0, 500.0
FAMILIES = ("D1", "D2", "D3", "D6")


def _f32(wav) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(wav, dtype=np.float32).reshape(-1))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-12)))


def _ramp(n: int) -> np.ndarray:
    """Raised-cosine 0 -> 1 over n samples."""
    if n <= 0:
        return np.zeros(0)
    return 0.5 - 0.5 * np.cos(np.pi * (np.arange(n) + 0.5) / n)


def _is_unmarked(m) -> bool:
    return m is None or str(m).strip().lower() in ("", "none")


# ------------------------------------------------------------------------------------------------------------ room tone
class RoomTone:
    """The clip's own non-speech noise as a seamless cycle; ``get(n, start)`` returns n samples at the measured level."""

    def __init__(self, cycle: np.ndarray, info: dict):
        self.cycle, self.info = cycle, info

    def get(self, n: int, start: int = 0) -> np.ndarray:
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        idx = (start + np.arange(n)) % self.cycle.size
        return self.cycle[idx].astype(np.float32)

    def __call__(self, n: int, start: int = 0) -> np.ndarray:
        return self.get(n, start)


def room_tone(wav, sr: int, word_times: list[dict], guard_s: float = 0.030, min_stretch_s: float = 0.060) -> RoomTone:
    """Estimate room tone from the quietest silences of the clip that overlap no word (words widened by ``guard_s``)."""
    wav = _f32(wav)
    total = wav.size / sr
    words = [(w["start"] - guard_s, w["end"] + guard_s) for w in word_times]
    stretches = []
    for s, e in silences(wav, sr, FLOOR_DB, min_s=min_stretch_s):
        lo = s
        for a, b in sorted(words) + [(total + 1, total + 2)]:
            if b <= lo:
                continue
            if a >= e:
                break
            if a > lo and a - lo >= min_stretch_s:
                stretches.append((lo, a))
            lo = max(lo, b)
        if e - lo >= min_stretch_s:
            stretches.append((lo, e))
    cands = []
    for s, e in stretches:
        a, b = int(round(s * sr)), int(round(e * sr))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
        seg = wav[a:b]
        if seg.size:
            cands.append((_rms(seg), a, b))
    if not cands:
        raise ValueError("room_tone: no non-speech stretch of at least %.0f ms" % (min_stretch_s * 1000))
    cands.sort()
    quiet = cands[0][0]
    use = [c for c in cands if c[0] <= quiet * 2.0 + 1e-9]          # within +6 dB of the quietest
    use.sort(key=lambda c: c[1])
    xf = int(round(0.020 * sr))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    pieces = [wav[a:b].astype(np.float64) for _, a, b in use]
    base = pieces[0]
    for p in pieces[1:]:
        m = min(xf, base.size // 2, p.size // 2)
        w = _ramp(m)
        join = base[-m:] * np.sqrt(1 - w) + p[:m] * np.sqrt(w) if m else np.zeros(0)
        base = np.concatenate([base[:base.size - m], join, p[m:]])
    level = _rms(base)
    if level < 1e-6:
        raise ValueError(f"room_tone: the quiet stretches are digital silence (rms {level:.2e})")
    m = min(xf, base.size // 4)
    w = _ramp(m)
    seam = base[-m:] * np.sqrt(1 - w) + base[:m] * np.sqrt(w)      # tail fades into head: the cycle repeats seamlessly
    cycle = np.concatenate([seam, base[m:base.size - m]])
    cycle = cycle - cycle.mean()
    cycle *= level / max(_rms(cycle), 1e-12)
    info = {"level_dbfs": round(_db(level), 2), "seconds_used": round(base.size / sr, 3), "stretches": [[round(a / sr, 4), round(b / sr, 4)] for _, a, b in use],
                "cycle_samples": int(cycle.size)}
    return RoomTone(cycle.astype(np.float32), info)


# ---------------------------------------------------------------------------------------------------------- D1 / D2
def insert_pause(wav, sr: int, at_s: float, ms: float, tone) -> tuple[np.ndarray, dict]:
    """Insert ``ms`` of room tone at ``at_s``. ``ms=0`` is the dose-0 twin: the same crossfade path with an empty fill, so the
    splice artefact is identical. Output length = input + round(ms * sr / 1000) samples exactly."""
    wav = _f32(wav)
    i = int(round(at_s * sr))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    if not 0 < i < wav.size:
        raise ValueError("insert_pause: at_s outside the clip")
    n = int(round(ms * sr / 1000.0))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    xf = min(int(round(XFADE_S * sr)), i, wav.size - i)  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    up = _ramp(xf)
    fill = np.asarray(tone(n + 2 * xf), dtype=np.float64)           # tone under the fade out of a, the gap, and the fade in of b
    out = np.empty(wav.size + n, dtype=np.float64)
    out[:i - xf] = wav[:i - xf]
    out[i + n + xf:] = wav[i + xf:]
    out[i - xf:i] = wav[i - xf:i] * (1 - up) + fill[:xf] * up
    out[i:i + n] = fill[xf:xf + n]
    out[i + n:i + n + xf] = wav[i:i + xf] * up + fill[xf + n:] * (1 - up)
    rec = {"op": "insert_pause", "at_s": float(at_s), "at_sample": i, "ms": float(ms), "inserted_samples": n, "inserted_seconds": n / sr,
               "xfade_samples": xf, "in_samples": int(wav.size), "out_samples": int(out.size), "fill_start": i, "fill_end": i + n}
    return out.astype(np.float32), rec


# -------------------------------------------------------------------------------------------------------------- D3
def cut_pause(wav, sr: int, gap_start: float, gap_end: float, residual_ms: float) -> tuple[np.ndarray, dict]:
    """Cut the gap ``[gap_start, gap_end]`` down to ``residual_ms`` (half kept on each side), joined with a 10 ms
    raised-cosine crossfade done in place (the two sides are blended over the join, nothing else is consumed). The dose-0
    twin is ``residual_ms = (gap_end - gap_start) * 1000``: the same path with nothing removed. Raises when the gap < 250 ms."""
    wav = _f32(wav)
    gap = gap_end - gap_start
    if gap < MIN_CUT_GAP_S - 1e-9:
        raise ValueError("cut_pause: gap %.0f ms < 250 ms, not eligible" % (gap * 1000))
    s, e = int(round(gap_start * sr)), int(round(gap_end * sr))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    res = int(round(residual_ms * sr / 1000.0))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    if res > e - s:
        raise ValueError("cut_pause: residual longer than the gap")
    r0 = s + res // 2
    r1 = e - (res - res // 2)
    half = min(int(round(XFADE_S * sr)) // 2, max(res // 2, 0) if res else 0, r0, wav.size - r1)  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    if r1 == r0:
        half = min(int(round(XFADE_S * sr)) // 2, r0, wav.size - r1)  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    up = _ramp(2 * half)
    a_part = wav[r0 - half:r0 + half].astype(np.float64)
    b_part = wav[r1 - half:r1 + half].astype(np.float64)
    join = a_part * (1 - up) + b_part * up
    out = np.concatenate([wav[:r0 - half], join, wav[r1 + half:]]).astype(np.float32)
    rec = {"op": "cut_pause", "gap_start_s": float(gap_start), "gap_end_s": float(gap_end), "gap_s": float(gap), "residual_ms": float(residual_ms),
               "cut_from": r0, "cut_to": r1, "removed_samples": r1 - r0, "removed_seconds": (r1 - r0) / sr, "residual_samples": res,
               "residual_seconds": res / sr, "xfade_samples": 2 * half, "in_samples": int(wav.size), "out_samples": int(out.size)}
    return out, rec


# --------------------------------------------------------------------------------------------------------- WSOLA
def wsola(x, sr: int, rate: float, frame_s: float = 0.030, tol_s: float = 0.010) -> np.ndarray:
    """Waveform-similarity overlap-add: duration / ``rate`` (rate > 1 = faster), pitch unchanged. rate 1.0 is the identity."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if rate <= 0:
        raise ValueError("rate must be positive")
    n_out = int(round(x.size / rate))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    if n_out == 0:
        return np.zeros(0, dtype=np.float32)
    L = int(round(frame_s * sr)) // 2 * 2  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    Hs = L // 2
    Ha = Hs * rate
    delta = int(round(tol_s * sr))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(L) / L)            # periodic hann: sums to 1 at 50% overlap
    M = int(np.ceil((n_out + Hs) / Hs)) + 2
    pad = 3 * L + int(np.ceil(Ha))
    need = pad + int(np.ceil((M - 1) * Ha)) + delta + 3 * L
    xp = np.concatenate([np.zeros(pad), x, np.zeros(max(need - pad - x.size, 0) + 3 * L)])
    csum = np.concatenate([[0.0], np.cumsum(xp ** 2)])
    buf = np.zeros(M * Hs + L)
    prev = None
    from numpy.lib.stride_tricks import sliding_window_view
    for m in range(M):
        nominal = int(round(pad + (m - 1) * Ha))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
        if prev is None:
            c = nominal
        else:
            tmpl = xp[prev + Hs:prev + Hs + L]
            lo = max(nominal - delta, 0)
            hi = nominal + delta
            cand = sliding_window_view(xp[lo:hi + L], L)                # (hi-lo+1, L)
            num = cand @ tmpl
            e = csum[lo + L:hi + L + 1] - csum[lo:hi + 1]
            score = num / np.sqrt(np.maximum(e, 1e-12) * max(float(tmpl @ tmpl), 1e-12))
            offs = np.arange(lo, hi + 1) - nominal
            score = score - 1e-6 * np.abs(offs) / max(delta, 1)           # a tie keeps the nominal position
            c = lo + int(np.argmax(score))
        buf[m * Hs:m * Hs + L] += xp[c:c + L] * win
        prev = c
    return buf[Hs:Hs + n_out].astype(np.float32)


def rush_start(wav, sr: int, word_times: list[dict], pct: float) -> tuple[np.ndarray, dict]:
    """D4: time-compress the span from 0 to the middle of the gap after the first third of the words by ``pct`` percent
    (10/20/30). The rest is untouched. ``pct=0`` runs the same WSOLA path at rate 1.0 (the dose-0 twin)."""
    wav = _f32(wav)
    n = len(word_times)
    if n < 3:
        raise ValueError("rush_start: needs at least 3 words")
    k = max(1, int(round(n / 3)))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    cut_s = (word_times[k - 1]["end"] + word_times[k]["start"]) / 2
    cut = min(max(int(round(cut_s * sr)), 1), wav.size - 1)  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    rate = 1.0 / (1.0 - pct / 100.0)
    head = wsola(wav[:cut], sr, rate)
    out = np.concatenate([head, wav[cut:]]).astype(np.float32)
    rec = {"op": "rush_start", "pct": float(pct), "rate": rate, "words_in_span": k, "span_end_s": cut / sr, "span_end_sample": cut,
               "span_in_samples": cut, "span_out_samples": int(head.size), "in_samples": int(wav.size), "out_samples": int(out.size), "engine": "wsola"}
    return out, rec


# ------------------------------------------------------------------------------------------------------------ WORLD
def _pw():
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import pyworld
        return pyworld
    except ImportError as exc:                                          # no fallback by design
        raise RuntimeError("pyworld is required for D5/D6/world_identity") from exc


def _world(wav, sr: int, f0_edit):
    """WORLD analysis -> ``f0_edit(f0, times)`` -> resynthesis, length restored. -> (wave, analysis info)."""
    pw = _pw()
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    f0, t = pw.dio(x, sr, f0_floor=F0_FLOOR, f0_ceil=F0_CEIL, frame_period=WORLD_PERIOD_MS)
    f0 = pw.stonemask(x, f0, t, sr)
    sp = pw.cheaptrick(x, f0, t, sr)
    ap = pw.d4c(x, f0, t, sr)
    new = np.asarray(f0_edit(f0.copy(), t), dtype=np.float64)
    y = pw.synthesize(new, sp, ap, sr, WORLD_PERIOD_MS)
    y = y[:x.size] if y.size >= x.size else np.pad(y, (0, x.size - y.size))
    return y.astype(np.float32), {"voiced_frames": int((f0 > 0).sum()), "frames": int(f0.size)}


def flatten_pitch(wav, sr: int, keep: float) -> tuple[np.ndarray, dict]:
    """D5: log-F0 deviations from the clip's voiced median scaled to ``keep`` (0.6/0.4/0.2). ``keep=1.0`` is the same
    analysis and resynthesis with nothing changed (dose-0 twin, and the WORLD identity null)."""
    med = {}

    def edit(f0, t):
        v = f0 > 0
        if v.any():
            med["hz"] = float(np.exp(np.median(np.log(f0[v]))))
            f0[v] = np.exp(np.log(med["hz"]) + keep * (np.log(f0[v]) - np.log(med["hz"])))
        return f0

    y, info = _world(wav, sr, edit)
    return y, dict(op="flatten_pitch", keep=float(keep), engine="pyworld(dio+stonemask,cheaptrick,d4c)", median_f0_hz=med.get("hz"),
                   in_samples=int(np.size(wav)), out_samples=int(y.size), **info)


def join_step(wav, sr: int, at_s: float, semitones: float, db: float) -> tuple[np.ndarray, dict]:
    """D6: from ``at_s`` on, F0 x 2^(semitones/12) (WORLD) and level + ``db`` (10 ms raised-cosine step). 0/0 = dose-0 twin
    through the same split and processing."""
    ratio = 2.0 ** (semitones / 12.0)

    def edit(f0, t):
        f0[(t >= at_s) & (f0 > 0)] *= ratio
        return f0

    y, info = _world(wav, sr, edit)
    i = int(round(at_s * sr))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    xf = int(round(XFADE_S * sr))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    g = 10.0 ** (db / 20.0)
    gain = np.ones(y.size)
    gain[i + xf:] = g
    gain[i:i + xf] = 1 + (g - 1) * _ramp(min(xf, max(y.size - i, 0)))[:max(min(xf, y.size - i), 0)]
    y = (y * gain).astype(np.float32)
    return y, dict(op="join_step", at_s=float(at_s), at_sample=i, semitones=float(semitones), db=float(db), f0_ratio=ratio,
                   engine="pyworld(dio+stonemask,cheaptrick,d4c)", in_samples=int(np.size(wav)), out_samples=int(y.size), **info)


# -------------------------------------------------------------------------------------------------------------- nulls
def opus_roundtrip(wav, sr: int, kbps: int = 32) -> tuple[np.ndarray | None, dict]:
    """Encode to Opus at ``kbps`` and decode back with ffmpeg; length restored. ``(None, record)`` when ffmpeg or libopus is absent."""
    wav = _f32(wav)
    exe = shutil.which("ffmpeg")
    if not exe:
        return None, {"op": "opus_roundtrip", "skipped": True, "reason": "ffmpeg not on PATH", "kbps": kbps}
    import soundfile as sf
    with tempfile.TemporaryDirectory() as d:
        src, enc, dec = Path(d, "in.wav"), Path(d, "x.opus"), Path(d, "out.wav")
        sf.write(src, wav, sr, subtype="FLOAT")
        r1 = subprocess.run([exe, "-v", "error", "-y", "-i", str(src), "-c:a", "libopus", "-b:a", f"{kbps}k", "-application", "audio", str(enc)],
                            capture_output=True, text=True, check=False)
        if r1.returncode:
            return None, {"op": "opus_roundtrip", "skipped": True, "reason": "libopus encode failed: " + r1.stderr.strip()[:200], "kbps": kbps}
        r2 = subprocess.run([exe, "-v", "error", "-y", "-i", str(enc), "-ar", str(sr), "-ac", "1", "-c:a", "pcm_f32le", str(dec)],
                            capture_output=True, text=True, check=False)
        if r2.returncode:
            return None, {"op": "opus_roundtrip", "skipped": True, "reason": "decode failed: " + r2.stderr.strip()[:200], "kbps": kbps}
        y, _ = sf.read(dec, dtype="float32")
    y = y.reshape(-1)
    y = y[:wav.size] if y.size >= wav.size else np.pad(y, (0, wav.size - y.size))
    return y.astype(np.float32), {"op": "opus_roundtrip", "skipped": False, "kbps": kbps, "in_samples": int(wav.size), "out_samples": int(y.size)}


def gain(wav, db: float = 1.0) -> tuple[np.ndarray, dict]:
    wav = _f32(wav)
    y = (wav * 10.0 ** (db / 20.0)).astype(np.float32)
    return y, {"op": "gain", "db": float(db), "in_samples": int(wav.size), "out_samples": int(y.size), "peak": float(np.abs(y).max()) if y.size else 0.0,
                   "clipped": bool(y.size and np.abs(y).max() > 1.0)}


def stretch(wav, sr: int, rate: float = 1.03) -> tuple[np.ndarray, dict]:
    """Uniform WSOLA time scaling (duration / rate)."""
    wav = _f32(wav)
    y = wsola(wav, sr, rate)
    return y, {"op": "stretch", "rate": float(rate), "engine": "wsola", "in_samples": int(wav.size), "out_samples": int(y.size)}


def world_identity(wav, sr: int) -> tuple[np.ndarray, dict]:
    y, rec = flatten_pitch(wav, sr, 1.0)
    rec["op"] = "world_identity"
    return y, rec


# --------------------------------------------------------------------------------------------------------- sites
def site_rng(clip_id: str):
    return rng_for("prosody_goal_bench", str(clip_id), seed=4)


def choose_sites(word_times: list[dict], family: str, rng, sil: list[tuple[float, float]] | None = None) -> dict | None:
    """Deterministic defect location for a clip (``rng`` from ``site_rng(clip_id)``), or None when no boundary is eligible.

    D1 unmarked boundary where ``lang`` changes; D2 unmarked boundary inside one protected ``group``; D3 comma boundary whose
    measured gap >= 250 ms; D6 a marked boundary in the middle 30-70% of the speech span.
    ``sil`` (silences in s, from ``acoustics.silences``) gives the measured gap; without it the gap is the words' own gap.
    Returns ``{boundary, at_s, gap_start, gap_end, gap_s, family}`` (at_s = middle of the gap)."""
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}")
    W = word_times
    pairs = list(itertools.pairwise(W))
    if sil is not None:
        measured = boundary_gaps([(w["start"], w["end"]) for w in W], sil)
    else:
        measured = [max(b["start"] - a["end"], 0.0) for a, b in pairs]
    span0, span1 = (W[0]["start"], W[-1]["end"]) if W else (0.0, 0.0)
    elig = []
    for i, (a, b) in enumerate(pairs):
        unmarked = _is_unmarked(a.get("mark_after"))
        if family == "D1":
            ok = unmarked and a.get("lang") != b.get("lang") and not (a.get("group") is not None and a.get("group") == b.get("group"))
        elif family == "D2":
            ok = unmarked and a.get("group") is not None and a.get("group") == b.get("group")
        elif family == "D3":
            ok = str(a.get("mark_after")).strip().lower() in COMMA_MARKS and measured[i] >= MIN_CUT_GAP_S - 1e-9
        else:
            mid = (a["end"] + b["start"]) / 2
            ok = (not unmarked) and span1 > span0 and 0.3 <= (mid - span0) / (span1 - span0) <= 0.7
        if ok:
            elig.append(i)
    if not elig:
        return None
    i = rng.choice(elig)
    a, b = pairs[i]
    gs, ge = a["end"], max(b["start"], a["end"])
    if family == "D3" and sil is not None:                              # the measured silence around the boundary, not the aligner's gap
        near = [(s, e) for s, e in sil if e > a["end"] - 0.040 and s < b["start"] + 0.040]
        if near:
            gs, ge = min(s for s, _ in near), max(e for _, e in near)
    return {"family": family, "boundary": i, "at_s": (gs + ge) / 2, "gap_start": gs, "gap_end": ge, "gap_s": ge - gs,
                "words": [a.get("word"), b.get("word")], "eligible": len(elig)}
