"""Binarised log-mel speaker descriptors and similarity functions (numpy only).

Interpretation of "mel-binarisation" (an assumption, see DECISIONS.md):
  1. 16 kHz mono log-mel spectrogram (HTK mel, triangular filters).
  2. Keep speech frames (within `vad_db` dB of the loudest frame).
  3. Binarise each time-frequency cell against a threshold taken from the same clip
     (per-bin percentile, or one global percentile), so the result is gain invariant.
  4. Summarise the binary pattern into a fixed-size, sentence-independent descriptor:
       rate  - per-mel-bin firing rate
       coact - phi correlation between mel bins `lag` apart (co-activation / harmonic structure)
       runs  - histogram of run lengths of 1s and 0s in 8 frequency bands (temporal texture)
       (and, for the frame-bag similarity, a deterministic subsample of binary frames)
  5. Similarity between two descriptors: mean over parts of cosine / pearson /
     weighted Jaccard / Hamming, or a frame-bag best-match Jaccard.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

SR = 16_000
PARTS_ALL = ("rate", "coact", "runs")
RUN_EDGES = (1, 2, 3, 5, 9, 17, 33)  # run-length bins: 1,2,3-4,5-8,9-16,17-32,33+
N_BANDS = 8


@dataclass(frozen=True)
class MelBinConfig:
    n_fft: int = 512
    win: int = 400          # 25 ms
    hop: int = 160          # 10 ms
    n_mels: int = 64
    fmin: float = 50.0
    fmax: float = 7600.0
    vad_db: float = 35.0    # frames quieter than (max frame energy - vad_db) are dropped
    binarise: str = "global"  # 'median' | 'percentile' | 'global'
    q: float = 50.0         # per-bin percentile when binarise == 'percentile'
    global_q: float = 60.0  # percentile of all log-mel cells when binarise == 'global'
    parts: tuple = PARTS_ALL
    lags: tuple = (1, 2, 3, 4, 6, 8)
    similarity: str = "cosine"  # 'cosine' | 'pearson' | 'jaccard' | 'hamming' | 'bagmatch'
    min_speech_frames: int = 50  # 0.5 s of speech
    max_bag_frames: int = 400


# ---------------------------------------------------------------- front end
def _mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f, float) / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (np.asarray(m, float) / 2595.0) - 1.0)

    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, ce, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - lo) / max(ce - lo, 1e-9)
        down = (hi - freqs) / max(hi - ce, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


_FB_CACHE: dict = {}


def log_mel(audio: np.ndarray, cfg: MelBinConfig = MelBinConfig()) -> tuple[np.ndarray, np.ndarray]:
    """Return (log-mel [T, n_mels] relative to the clip's loudest cell, frame energy in dB re loudest frame).

    The log is taken of power / max power, so the result is invariant to a gain change."""
    x = np.asarray(audio, dtype=np.float64)
    if len(x) < cfg.win or not np.all(np.isfinite(x)):
        return np.zeros((0, cfg.n_mels)), np.zeros(0)
    n = 1 + (len(x) - cfg.win) // cfg.hop
    idx = np.arange(cfg.win)[None, :] + cfg.hop * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(cfg.win)[None, :]
    power = np.abs(np.fft.rfft(frames, n=cfg.n_fft, axis=1)) ** 2
    key = (cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
    if key not in _FB_CACHE:
        _FB_CACHE[key] = _mel_filterbank(SR, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
    mel = power @ _FB_CACHE[key].T
    peak = mel.max()
    if not np.isfinite(peak) or peak <= 1e-20:
        return np.zeros((0, cfg.n_mels)), np.zeros(0)
    lm = np.log(np.maximum(mel / peak, 1e-10))
    tot = power.sum(1)
    energy_db = 10 * np.log10(np.maximum(tot / tot.max(), 1e-12))
    return lm, energy_db


# ---------------------------------------------------------------- binarisation
def speech_mask(energy_db: np.ndarray, cfg: MelBinConfig) -> np.ndarray:
    return energy_db > -cfg.vad_db


def binarise(lm: np.ndarray, speech: np.ndarray, cfg: MelBinConfig = MelBinConfig()) -> np.ndarray:
    """Binary time-frequency pattern [T, n_mels] (bool). Thresholds use speech frames only."""
    if lm.shape[0] == 0 or speech.sum() == 0:
        return np.zeros(lm.shape, bool)
    sp = lm[speech]
    if cfg.binarise in ("median", "percentile"):
        q = 50.0 if cfg.binarise == "median" else cfg.q
        thr = np.percentile(sp, q, axis=0, method="lower")[None, :]
    elif cfg.binarise == "global":
        thr = np.percentile(sp, cfg.global_q, method="lower")
    else:
        raise ValueError(f"unknown binarise mode {cfg.binarise}")
    return lm > thr


# ---------------------------------------------------------------- descriptor parts
def _rate(B: np.ndarray) -> np.ndarray:
    return B.mean(0)


def _coact(B: np.ndarray, lags) -> np.ndarray:
    X = B.astype(np.float64)
    X = X - X.mean(0)
    sd = X.std(0)
    ok = sd > 1e-9
    Z = np.where(ok, X / np.where(ok, sd, 1.0), 0.0)
    C = Z.T @ Z / len(Z)
    return np.concatenate([np.diagonal(C, offset=lag) for lag in lags])


def _runs_hist(seq: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Histogram (ones then zeros) of run lengths of `seq` inside contiguous `valid` segments."""
    h = np.zeros((2, len(RUN_EDGES)))
    T = len(seq)
    i = 0
    while i < T:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j < T and valid[j]:
            j += 1
        s = seq[i:j].astype(np.int8)
        change = np.flatnonzero(np.diff(s)) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [len(s)]])
        for st, en in zip(starts, ends):
            b = np.searchsorted(RUN_EDGES, en - st, side="right") - 1
            h[0 if s[st] else 1, b] += 1
        i = j
    tot = h.sum()
    return (h / tot).ravel() if tot > 0 else h.ravel()


def _runs(B: np.ndarray, speech: np.ndarray) -> np.ndarray:
    M = B.shape[1]
    edges = np.linspace(0, M, N_BANDS + 1).astype(int)
    out = []
    for b in range(N_BANDS):
        band = B[:, edges[b]:edges[b + 1]].mean(1) > 0.5
        out.append(_runs_hist(band, speech))
    return np.concatenate(out)


def describe(audio: np.ndarray, cfg: MelBinConfig = MelBinConfig()) -> dict | None:
    """Fixed-size descriptor dict (part -> vector, plus '_frames' bag), or None if too little speech."""
    lm, edb = log_mel(audio, cfg)
    if lm.shape[0] == 0:
        return None
    speech = speech_mask(edb, cfg)
    if speech.sum() < cfg.min_speech_frames:
        return None
    B = binarise(lm, speech, cfg)
    Bs = B[speech]
    desc = {}
    if "rate" in cfg.parts:
        desc["rate"] = _rate(Bs)
    if "coact" in cfg.parts:
        desc["coact"] = _coact(Bs, cfg.lags)
    if "runs" in cfg.parts:
        desc["runs"] = _runs(B, speech)
    take = np.linspace(0, len(Bs) - 1, min(len(Bs), cfg.max_bag_frames)).astype(int)
    desc["_frames"] = Bs[take]
    return desc


def profile(descs: list[dict]) -> dict:
    """Person profile: mean of several clips' descriptors (frame bags are concatenated)."""
    out = {}
    for k in descs[0]:
        out[k] = np.concatenate([d[k] for d in descs]) if k == "_frames" else np.mean([d[k] for d in descs], 0)
    return out


# ---------------------------------------------------------------- standardisation
def fit_standardiser(descs: list[dict], parts=PARTS_ALL) -> dict:
    """Per-dimension mean and std of each part over a background set (development data only)."""
    st = {}
    for p in parts:
        M = np.stack([d[p] for d in descs if p in d])
        st[p] = (M.mean(0), np.maximum(M.std(0), 1e-6))
    return st


# ---------------------------------------------------------------- similarities
def _sim_vec(a: np.ndarray, b: np.ndarray, kind: str, part: str) -> float:
    if kind in ("cosine", "pearson"):
        if kind == "pearson":
            a, b = a - a.mean(), b - b.mean()
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return 0.0 if na < 1e-12 or nb < 1e-12 else float(a @ b / (na * nb))
    if part == "coact":  # phi in [-1, 1] -> [0, 1] so Jaccard / Hamming are defined
        a, b = (a + 1) / 2, (b + 1) / 2
    if kind == "jaccard":
        den = np.maximum(a, b).sum()
        return 1.0 if den < 1e-12 else float(np.minimum(a, b).sum() / den)
    if kind == "hamming":
        return float(1.0 - np.mean(np.abs(a - b)))
    raise ValueError(kind)


def bag_match(Fa: np.ndarray, Fb: np.ndarray) -> float:
    """Symmetric mean best-match Jaccard between two bags of binary frames (content independent)."""
    A, B = Fa.astype(np.float32), Fb.astype(np.float32)
    inter = A @ B.T
    union = A.sum(1)[:, None] + B.sum(1)[None, :] - inter
    jac = inter / np.maximum(union, 1.0)
    return float(0.5 * (jac.max(1).mean() + jac.max(0).mean()))


def similarity(da: dict, db: dict, cfg: MelBinConfig = MelBinConfig(), stats: dict | None = None) -> float:
    if cfg.similarity == "bagmatch":
        return bag_match(da["_frames"], db["_frames"])
    sims = []
    for p in cfg.parts:
        a, b = da[p], db[p]
        if stats is not None and cfg.similarity in ("cosine", "pearson"):
            mu, sd = stats[p]
            a, b = (a - mu) / sd, (b - mu) / sd
        sims.append(_sim_vec(a, b, cfg.similarity, p))
    return float(np.mean(sims))


def with_(cfg: MelBinConfig, **kw) -> MelBinConfig:
    return replace(cfg, **kw)
