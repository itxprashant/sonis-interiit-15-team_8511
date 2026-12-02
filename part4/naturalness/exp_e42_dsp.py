"""Experiment E42 (Step 1 - Lightweight DSP Continuity & Vocoder Features):
Extract pure-NumPy/SciPy acoustic splice, phase-acceleration, cross-frame LPC residual jump,
F0 jump, detrended CPP, high-band flatness, and 2-8 Hz modulation features for all cached sets:
  arena (2 shards/lang), real (480), mango_clean (1000), mango_noisy (400), blizzard (1040).

Writes data/cache/e42_dsp.npz (keys match Data() + 'feat_names'). Zero neural inference, no heavy.lock needed.

Usage:
    python -m naturalness.exp_e42_dsp extract
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "2"

import sys
import time
from pathlib import Path

import librosa
import numpy as np

CACHE = Path("data/cache")
OUT = CACHE / "e42_dsp.npz"
SR = 16000

FEAT_NAMES = [
    "neg_e34_jr",
    "neg_vj_mel_p98_med",
    "neg_vj_mel_p99_med",
    "neg_vj_mfcc_p98_med",
    "neg_vj_dmfcc_p98_med",
    "neg_vs_mfcc_p98_med",
    "neg_vj_phase2_p98_med",
    "neg_vj_phase2_mean",
    "neg_vj_f0_jump_p95",
    "neg_lpc_cross_p95_med",
    "neg_lpc_cross_p98",
    "neg_lpc_self_mean",
    "lpc_self_std",
    "voiced_cpp_mean",
    "voiced_cpp_std",
    "voiced_cpp_detrend_std",
    "neg_voiced_hb_flat",
    "hi_lo_mel_var_ratio",
    "neg_syl_mod_2_8hz",
    "voiced_frac",
]


def _batched_lpc_residuals(X_prev: np.ndarray, X_cur: np.ndarray, order: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized batched LPC self-residual & cross-frame residual energy ratio."""
    ok = (np.var(X_prev, axis=1) > 1e-11) & (np.var(X_cur, axis=1) > 1e-11)
    X_prev, X_cur = X_prev[ok], X_cur[ok]
    if len(X_cur) < 6:
        return np.array([], np.float64), np.array([], np.float64)
    A_prev = librosa.lpc(X_prev, order=order, axis=-1)
    A_cur = librosa.lpc(X_cur, order=order, axis=-1)
    W = np.lib.stride_tricks.sliding_window_view(X_cur, order + 1, axis=1)[:, :, ::-1]
    e0 = np.sum(X_cur[:, order:] ** 2, axis=1) + 1e-12
    r_cur = np.einsum("kti,ki->kt", W, A_cur)
    r_cross = np.einsum("kti,ki->kt", W, A_prev)
    e_cur = np.sum(r_cur ** 2, axis=1) / e0
    e_cross = np.sum(r_cross ** 2, axis=1) / e0
    ok_res = np.isfinite(e_cur) & np.isfinite(e_cross)
    return np.clip(e_cur[ok_res], 1e-12, 10.0), np.clip(e_cross[ok_res], 1e-12, 50.0)


def _detrend_std(x: np.ndarray) -> float:
    if len(x) < 10:
        return float(np.std(x))
    t = np.linspace(-1.0, 1.0, len(x))
    slope, intercept = np.polyfit(t, x, 1)
    return float(np.std(x - (slope * t + intercept)))


def extract_dsp_vec(w: np.ndarray) -> np.ndarray:
    """Compute FEAT_NAMES float32 vector for 16 kHz waveform w (capped at 15 s)."""
    out = np.full(len(FEAT_NAMES), np.nan, dtype=np.float32)
    w = np.asarray(w[: 15 * SR], dtype=np.float64)
    if len(w) < int(0.8 * SR) or not np.all(np.isfinite(w)) or np.max(np.abs(w)) < 1e-6:
        return out
    hop, win = 160, 400
    S = librosa.feature.melspectrogram(y=w, sr=SR, n_fft=512, win_length=win, hop_length=hop, n_mels=80)
    M = np.log(S + 1e-10).T
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(S + 1e-10), n_mfcc=20).T
    rms = librosa.feature.rms(y=w, frame_length=win, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(w, frame_length=win, hop_length=hop)[0]
    Z = librosa.stft(w, n_fft=512, hop_length=hop, win_length=win, center=True)
    mag = np.abs(Z).T
    ang = np.angle(Z).T

    n_fr = 1 + (len(w) - 640) // hop
    n = min(len(M), len(rms), len(zcr), len(mfcc), len(mag), n_fr)
    if n < 30:
        return out
    M, mfcc, rms, zcr, mag, ang = M[:n], mfcc[:n], rms[:n], zcr[:n], mag[:n], ang[:n]
    e_db = 20.0 * np.log10(rms + 1e-9)

    idx = np.arange(640)[None, :] + hop * np.arange(n)[:, None]
    fr = w[idx] * np.hanning(640)[None, :]
    spec_db = 20.0 * np.log10(np.abs(np.fft.rfft(fr, 1024, axis=1)) + 1e-10)
    ceps = np.fft.irfft(spec_db, axis=1)[:, :512]
    q = np.arange(512) / SR
    band = (q >= 1 / 330) & (q <= 1 / 60)
    qb, cb = q[band], ceps[:, band]
    cpp_f = cb.max(axis=1) - np.median(cb, axis=1)
    log_f0_f = -np.log(qb[np.argmax(cb, axis=1)] + 1e-9)

    e_hi = np.percentile(e_db, 95) - 22.0
    act = e_db > e_hi
    if act.sum() < 20:
        return out
    voiced = act & (zcr < 0.15) & (cpp_f > np.percentile(cpp_f[act], 25))
    dE = np.abs(np.diff(e_db, prepend=e_db[0]))

    v_join = np.zeros(n, dtype=bool)
    v_steady = np.zeros(n, dtype=bool)
    if n >= 7:
        v5 = voiced[:-4] & voiced[1:-3] & voiced[2:-2] & voiced[3:-1] & voiced[4:]
        v_join[2:-2] = v5
        e5 = (dE[1:-3] < 3.5) & (dE[2:-2] < 3.5) & (dE[3:-1] < 3.5)
        v_steady[2:-2] = v5 & e5

    # [0] neg_e34_jr
    t_e34 = np.where((e_db[:-2] > e_hi) & (zcr[:-2] < 0.15) &
                     (e_db[1:-1] > e_hi) & (zcr[1:-1] < 0.15) &
                     (e_db[2:] > e_hi) & (zcr[2:] < 0.15))[0] + 1
    if len(t_e34) >= 15:
        a_old = np.linalg.norm(M[t_e34 + 1] - 2 * M[t_e34] + M[t_e34 - 1], axis=1)
        out[0] = -float(np.percentile(a_old, 98) / (np.median(a_old) + 1e-9))

    # [19] voiced_frac
    out[19] = float(v_join.sum() / max(int(act.sum()), 1))

    # [1..12] v_join features
    if v_join.sum() >= 20:
        tj = np.where(v_join)[0]
        a_mel = np.linalg.norm(M[tj + 1] - 2 * M[tj] + M[tj - 1], axis=1)
        a_mfcc = np.linalg.norm(mfcc[tj + 1, 1:] - 2 * mfcc[tj, 1:] + mfcc[tj - 1, 1:], axis=1)
        d_mfcc = np.linalg.norm(mfcc[tj + 1, 1:] - mfcc[tj, 1:], axis=1)
        out[1] = -float(np.percentile(a_mel, 98) / (np.median(a_mel) + 1e-9))
        out[2] = -float(np.percentile(a_mel, 99) / (np.median(a_mel) + 1e-9))
        out[3] = -float(np.percentile(a_mfcc, 98) / (np.median(a_mfcc) + 1e-9))
        out[4] = -float(np.percentile(d_mfcc, 98) / (np.median(d_mfcc) + 1e-9))

        dphi2 = np.angle(np.exp(1j * (ang[tj + 1, 4:48] - 2 * ang[tj, 4:48] + ang[tj - 1, 4:48])))
        wts = mag[tj, 4:48] + 1e-9
        phase_err = np.sum(wts * np.abs(dphi2), axis=1) / np.sum(wts, axis=1)
        out[6] = -float(np.percentile(phase_err, 98) / (np.median(phase_err) + 1e-9))
        out[7] = -float(np.mean(phase_err))

        d2_f0 = np.abs(log_f0_f[tj + 1] - 2 * log_f0_f[tj] + log_f0_f[tj - 1])
        out[8] = -float(np.percentile(d2_f0, 95))

        step = max(1, len(tj) // 45)
        tj_s = tj[::step]
        e_cur, e_cross = _batched_lpc_residuals(fr[tj_s - 1], fr[tj_s], order=12)
        if len(e_cur) >= 6:
            xjump = e_cross / (e_cur + 1e-9)
            out[9] = -float(np.percentile(xjump, 95) / (np.median(xjump) + 1e-9))
            out[10] = -float(np.percentile(xjump, 98))
            out[11] = -float(np.mean(np.log(e_cur + 1e-9)))
            out[12] = float(np.std(np.log(e_cur + 1e-9)))

    # [5, 13..17] v_steady features
    if v_steady.sum() >= 20:
        tv = np.where(v_steady)[0]
        a_mfcc_s = np.linalg.norm(mfcc[tv + 1, 1:] - 2 * mfcc[tv, 1:] + mfcc[tv - 1, 1:], axis=1)
        out[5] = -float(np.percentile(a_mfcc_s, 98) / (np.median(a_mfcc_s) + 1e-9))
        cpp_v = cpp_f[tv]
        out[13] = float(np.mean(cpp_v))
        out[14] = float(np.std(cpp_v))
        out[15] = _detrend_std(cpp_v)
        hb = np.maximum(mag[tv, 80:192] ** 2, 1e-12)
        hb_flat = np.exp(np.mean(np.log(hb), axis=1)) / (np.mean(hb, axis=1) + 1e-12)
        out[16] = -float(np.mean(hb_flat))
        hi_var = float(np.mean(np.var(M[tv, 50:], axis=0)))
        lo_var = float(np.mean(np.var(M[tv, :25], axis=0))) + 1e-9
        out[17] = hi_var / lo_var

    # [18] neg_syl_mod_2_8hz
    env = rms - np.mean(rms)
    freqs = np.fft.rfftfreq(len(env), d=hop / SR)
    P = np.abs(np.fft.rfft(env)) ** 2
    tot_ac = P[freqs > 0.5].sum() + 1e-12
    out[18] = -float(P[(freqs >= 2.0) & (freqs <= 8.0)].sum() / tot_ac)
    return out


def stage_extract() -> None:
    import csv
    import glob
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    from naturalness.common import load_audio_16k
    from naturalness.exp_e16_speecharena import decode as arena_decode, shard_files
    from naturalness.exp_e19_arena_train import N_SHARDS, REPO, REV, shard_ids
    from naturalness.exp_e38_tiered import Data
    from naturalness.exp_e40_aasist import AUDIO as E40_AUDIO, blizzard_items, real_items
    from naturalness.noise import TEST_SNR, add_noise
    from naturalness.robust import noisy_subset
    from naturalness.strategies import load as mango_load

    started = time.time()
    d = dict(np.load(OUT)) if OUT.exists() else {}
    d["feat_names"] = np.array(FEAT_NAMES)

    def save_checkpoint():
        tmp = OUT.with_name(OUT.stem + ".tmp.npz")
        np.savez(tmp, **d)
        os.replace(tmp, OUT)

    # 1. Real (test_real 200 + dev_real 280)
    n_new = 0
    for r in real_items():
        k = f"real/{r['clip_id']}"
        if k not in d:
            w, sr = sf.read(r["path"], dtype="float32", always_2d=True)
            assert sr == 16000
            d[k] = extract_dsp_vec(w.mean(axis=1))
            n_new += 1
    D = Data()
    real_path_map = {}
    for f in glob.glob("data/native/*/clips.csv"):
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                real_path_map[f"real/{r['clip_id']}"] = r["path"]
    for L in ("hi", "ta"):
        for k in D.X.S[L]["dev_real"]["keys"]:
            if k not in d:
                w, sr = sf.read(real_path_map[k], dtype="float32", always_2d=True)
                assert sr == 16000
                d[k] = extract_dsp_vec(w.mean(axis=1))
                n_new += 1
    print(f"[real] +{n_new} ({time.time() - started:.1f}s)", flush=True)
    if n_new:
        save_checkpoint()

    # 2. MANGO clean + noisy (1000 + 400)
    _, meta = mango_load()
    noisy_idx = set(noisy_subset(meta))
    n_new = 0
    for i, r in enumerate(meta["table"]):
        kc = f"mango_clean/{r['clip_id']}"
        kn = f"mango_noisy/{r['clip_id']}"
        need_c = kc not in d
        need_n = (i in noisy_idx) and (kn not in d)
        if need_c or need_n:
            w = load_audio_16k(r["audio_path"])
            if need_c:
                d[kc] = extract_dsp_vec(w)
                n_new += 1
            if need_n:
                d[kn] = extract_dsp_vec(add_noise(w, r["clip_id"], "test", TEST_SNR))
                n_new += 1
    print(f"[mango] +{n_new} ({time.time() - started:.1f}s)", flush=True)
    if n_new:
        save_checkpoint()

    # 3. Blizzard (1040)
    n_new = 0
    for c in blizzard_items():
        k = f"bz/{c[0]}"
        if k not in d:
            npy = E40_AUDIO / "blizzard" / (c[0].replace("/", "__") + ".npy")
            w = np.load(npy) if npy.exists() else load_audio_16k(c[1])
            d[k] = extract_dsp_vec(w)
            n_new += 1
    print(f"[blizzard] +{n_new} ({time.time() - started:.1f}s)", flush=True)
    if n_new:
        save_checkpoint()

    # 4. Arena (exam shards + DEV train shards)
    n_new = 0
    for L in ("hi", "ta"):
        needed_train = {k.split("/", 1)[1] for k in D.X.S[L]["train"]["keys"] if k not in d}
        for f in shard_files(L):
            pf = pq.ParquetFile(f)
            for b in pf.iter_batches(batch_size=16, columns=["audio_a", "audio_b"], use_threads=False):
                for col in ("audio_a", "audio_b"):
                    for a in b.column(col).to_pylist():
                        if a is None:
                            continue
                        k = f"arena/{a['path']}"
                        if k not in d:
                            d[k] = extract_dsp_vec(arena_decode(a["bytes"]))
                            n_new += 1
        if needed_train:
            for s in shard_ids(L)[1]:
                fn = f"{L}/val-{s:05d}-of-{N_SHARDS[L]:05d}.parquet"
                p = Path(hf_hub_download(REPO, fn, repo_type="dataset", revision=REV, local_files_only=True))
                pf = pq.ParquetFile(p)
                for b in pf.iter_batches(batch_size=16, columns=["audio_a", "audio_b"], use_threads=False):
                    for col in ("audio_a", "audio_b"):
                        for a in b.column(col).to_pylist():
                            if a is None or a["path"] not in needed_train:
                                continue
                            k = f"arena/{a['path']}"
                            if k not in d:
                                d[k] = extract_dsp_vec(arena_decode(a["bytes"]))
                                needed_train.discard(a["path"])
                                n_new += 1
        print(f"[arena {L}] +{n_new} ({time.time() - started:.1f}s)", flush=True)
    if n_new:
        save_checkpoint()
    print(f"DONE: {len(d) - 1} clips saved to {OUT} ({(time.time() - started) / 60:.2f} min)", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "extract"
    if cmd == "extract":
        stage_extract()
    else:
        raise SystemExit(f"unknown cmd {cmd}")
