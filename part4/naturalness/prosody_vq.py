"""Per-clip prosody and voice-quality descriptors (Praat via parselmouth) for naturalness.

Chosen from the literature review in DECISIONS.md (2026-10-30): phoneme-level F0/duration features
improve MOS prediction on neural TTS (arXiv 2211.00342); synthetic excitation is too periodic, so
jitter/shimmer differ between real and synthetic speech (shimmer most); too-high CPPS sounds robotic;
alpha ratio, L1-L0 and CPPS carry voice-quality information that predicts perceived naturalness
(arXiv 2511.02104). All pitch measures are in semitones relative to the clip's own median, so they
describe dynamics, not the speaker's voice.
"""

from __future__ import annotations

import numpy as np

SR = 16_000
FEATURES = (
    "f0_std", "f0_range", "f0_delta_std", "voiced_ratio",
    "int_std", "int_delta_std", "pause_rate", "pause_mean", "nuclei_rate",
    "jitter", "shimmer", "hnr", "cpps", "alpha_ratio", "l1_l0",
)


def _band_db(spec_db: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> float:
    k = (freqs >= lo) & (freqs < hi)
    return float(10 * np.log10(np.mean(10 ** (spec_db[k] / 10)) + 1e-12))


def cpp(wave: np.ndarray, voiced: np.ndarray, frame: int = 640, hop: int = 160) -> float:
    """Cepstral peak prominence (dB), averaged over voiced 40 ms frames: height of the cepstral peak in
    the 60-330 Hz pitch quefrency band above a straight line fitted to the cepstrum over that band.
    Numpy replacement for Praat's PowerCepstrogram CPPS, which is ~100x slower."""
    x = np.asarray(wave, np.float64)
    if len(x) < frame:
        return np.nan
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(frame)[None, :]
    keep = voiced[: n] if len(voiced) >= n else np.pad(voiced, (0, n - len(voiced)))
    frames = frames[keep[:n]]
    if len(frames) < 5:
        return np.nan
    spec_db = 20 * np.log10(np.abs(np.fft.rfft(frames, 1024, axis=1)) + 1e-10)
    ceps = np.fft.irfft(spec_db, axis=1)[:, :512]
    q = np.arange(512) / SR
    band = (q >= 1 / 330) & (q <= 1 / 60)
    qb, cb = q[band], ceps[:, band]
    slope, icpt = np.polyfit(qb, cb.T, 1)
    k = cb.argmax(axis=1)
    peak = cb[np.arange(len(cb)), k]
    return float(np.mean(peak - (slope * qb[k] + icpt)))


def describe(wave: np.ndarray) -> np.ndarray:
    """Fixed-length float vector (FEATURES order); NaN where a measure is undefined."""
    import parselmouth
    from parselmouth.praat import call

    out = dict.fromkeys(FEATURES, np.nan)
    snd = parselmouth.Sound(np.asarray(wave, np.float64), sampling_frequency=SR)
    dur = snd.get_total_duration()

    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=70.0, pitch_ceiling=500.0)
    f0 = pitch.selected_array["frequency"]
    voiced = f0 > 0
    out["voiced_ratio"] = float(voiced.mean()) if len(f0) else np.nan
    if voiced.sum() >= 20:
        st = 12 * np.log2(f0[voiced] / np.median(f0[voiced]))
        out["f0_std"] = float(st.std())
        out["f0_range"] = float(np.percentile(st, 95) - np.percentile(st, 5))
        st_all = np.where(voiced, 12 * np.log2(np.where(voiced, f0, 1.0) / np.median(f0[voiced])), np.nan)
        d = np.diff(st_all)
        d = d[np.isfinite(d)]
        out["f0_delta_std"] = float(d.std()) if len(d) > 5 else np.nan

    inten = snd.to_intensity(minimum_pitch=75.0, time_step=0.01)
    idb = inten.values[0]
    if len(idb) > 10:
        n = min(len(idb), len(voiced))
        vi = idb[:n][voiced[:n]]
        if len(vi) > 10:
            out["int_std"] = float(vi.std())
            out["int_delta_std"] = float(np.diff(vi).std())
        # pauses: frames >25 dB below the 95th percentile, internal runs >= 150 ms
        sil = idb < (np.percentile(idb, 95) - 25.0)
        speech = np.where(~sil)[0]
        if len(speech):
            core = sil[speech[0]: speech[-1] + 1]
            runs, cur = [], 0
            for s in core:
                if s:
                    cur += 1
                elif cur:
                    runs.append(cur)
                    cur = 0
            pauses = [r * 0.01 for r in runs if r >= 15]
            speech_s = max((speech[-1] - speech[0] + 1) * 0.01, 1e-3)
            out["pause_rate"] = len(pauses) / speech_s
            out["pause_mean"] = float(np.mean(pauses)) if pauses else 0.0
            # syllable-nucleus proxy (de Jong & Wempe style): intensity peaks >2 dB above neighbouring dips
            seg = idb[speech[0]: speech[-1] + 1]
            peaks = 0
            last_dip = seg[0]
            for i in range(1, len(seg) - 1):
                if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1] and seg[i] - last_dip > 2.0 and seg[i] > np.median(seg):
                    peaks += 1
                    last_dip = seg[i]
                last_dip = min(last_dip, seg[i])
            out["nuclei_rate"] = peaks / speech_s

    try:
        pp = call(snd, "To PointProcess (periodic, cc)", 70.0, 500.0)
        out["jitter"] = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        out["shimmer"] = call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    except Exception:
        pass
    try:
        hnr = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=75.0)
        hv = hnr.values[0]
        hv = hv[hv > -200]
        out["hnr"] = float(hv.mean()) if len(hv) else np.nan
    except Exception:
        pass
    out["cpps"] = cpp(wave, voiced)
    # long-term average spectrum via Welch (one numpy pass instead of one Praat call per bin)
    from scipy.signal import welch
    freqs, psd = welch(np.asarray(wave, np.float64), fs=SR, nperseg=512)
    spec = 10 * np.log10(psd + 1e-20)
    out["alpha_ratio"] = _band_db(spec, freqs, 1000, 5000) - _band_db(spec, freqs, 50, 1000)
    out["l1_l0"] = _band_db(spec, freqs, 300, 800) - _band_db(spec, freqs, 0, 300)
    vec = np.array([out[k] for k in FEATURES], dtype=np.float64)
    vec[~np.isfinite(vec)] = np.nan
    return vec
