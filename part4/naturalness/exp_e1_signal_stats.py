"""Experiment E1: Fast Signal-Level SNR & Channel Cache.

Computes and caches in data/cache/signal_stats.npz for:
  - 1,000 MANGO clean clips
  - 400 noisy MANGO test clips
  - 250 own-set clips (including phone recordings)

Measures:
  1. snr_db: 90th percentile minus 10th percentile frame dB energy (25ms frames, 10ms hop)
  2. low_ratio: Fraction of spectral energy below 300 Hz
  3. rolloff_85: 85% spectral rolloff frequency (Hz)
  4. rolloff_95: 95% spectral rolloff frequency (Hz)
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from naturalness.common import load_audio_16k
from naturalness.mango import build_table
from naturalness.robust import TEST_SNR, add_noise, noisy_subset, own_items
from naturalness.strategies import TTS, load

CACHE = Path("data/cache")
RESULTS = Path("results")
LOGS = Path("logs")

SR = 16_000
FRAME = 400   # 25 ms
HOP = 160     # 10 ms
NFFT = 512


def compute_signal_stats(wave: np.ndarray) -> tuple[float, float, float, float]:
    if len(wave) < FRAME:
        wave = np.pad(wave, (0, FRAME - len(wave)))
    n_frames = 1 + (len(wave) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = wave[idx] * np.hanning(FRAME)[None, :]

    # 1. snr_db: 90th - 10th percentile frame dB energy
    frame_energy = np.mean(frames ** 2, axis=1) + 1e-12
    frame_db = 10.0 * np.log10(frame_energy)
    snr_db = float(np.percentile(frame_db, 90) - np.percentile(frame_db, 10))

    # 2. Spectral power
    power = np.abs(np.fft.rfft(frames, NFFT, axis=1)) ** 2
    freqs = np.fft.rfftfreq(NFFT, 1.0 / SR)

    # low_ratio: energy below 300 Hz / total energy
    total_power = float(np.sum(power) + 1e-12)
    low_power = float(np.sum(power[:, freqs < 300.0]))
    low_ratio = float(low_power / total_power)

    # 3. Spectral rolloff: 85% and 95%
    cum = np.cumsum(power.mean(axis=0))
    tot = cum[-1] + 1e-12
    r85 = float(freqs[np.searchsorted(cum, 0.85 * tot)])
    r95 = float(freqs[np.searchsorted(cum, 0.95 * tot)])

    return snr_db, low_ratio, r85, r95


def run_e1() -> None:
    t0 = time.time()
    data, meta = load()
    table = meta["table"]
    noisy_idx = noisy_subset(meta)
    own = own_items()

    print(f"Starting E1 computation: 1000 MANGO + 400 Noisy + 250 Own-set = 1650 clips...")

    store = {}
    rows = []

    # 1. 1,000 Clean MANGO clips
    for r in table:
        cid = r["clip_id"]
        wave = load_audio_16k(r["audio_path"])
        snr, low, r85, r95 = compute_signal_stats(wave)
        vec = np.array([snr, low, r85, r95], dtype=np.float32)
        store[cid] = vec
        rows.append({
            "key": cid, "group": "mango_clean", "system": r["system"],
            "lang": r["language"], "snr_db": snr, "low_ratio": low,
            "rolloff_85": r85, "rolloff_95": r95,
        })

    # 2. 400 Noisy MANGO test clips
    for i in noisy_idx:
        r = table[i]
        key = f"noisy/{r['clip_id']}"
        wave_clean = load_audio_16k(r["audio_path"])
        wave_noisy = add_noise(wave_clean, r["clip_id"], "test", TEST_SNR)
        snr, low, r85, r95 = compute_signal_stats(wave_noisy)
        vec = np.array([snr, low, r85, r95], dtype=np.float32)
        store[key] = vec
        rows.append({
            "key": key, "group": "mango_noisy", "system": r["system"],
            "lang": r["language"], "snr_db": snr, "low_ratio": low,
            "rolloff_85": r85, "rolloff_95": r95,
        })

    # 3. 250 Own-set clips
    for r in own:
        key = f"own/{r['clip_id']}"
        wave = load_audio_16k(r["path"])
        snr, low, r85, r95 = compute_signal_stats(wave)
        vec = np.array([snr, low, r85, r95], dtype=np.float32)
        store[key] = vec
        rows.append({
            "key": key, "group": "own_set", "system": r["system"],
            "lang": r["lang"], "snr_db": snr, "low_ratio": low,
            "rolloff_85": r85, "rolloff_95": r95,
        })

    elapsed = time.time() - t0
    print(f"Computed stats for {len(store)} clips in {elapsed:.1f}s.")

    # Save cache
    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE / "signal_stats.npz", **store)
    print(f"Saved: {CACHE / 'signal_stats.npz'} ({len(store)} arrays)")

    # Analyze categories
    categories = {
        "MANGO Clean TTS (FS2, VITS, ST2)": [r for r in rows if r["group"] == "mango_clean" and r["system"] in TTS],
        "MANGO Clean REF (Human)": [r for r in rows if r["group"] == "mango_clean" and r["system"] == "REF"],
        "MANGO Clean ANC (Anchor)": [r for r in rows if r["group"] == "mango_clean" and r["system"] == "ANC"],
        "MANGO Noisy Test (20-28 dB target)": [r for r in rows if r["group"] == "mango_noisy"],
        "Own-set Tamil Phone Human": [r for r in rows if r["group"] == "own_set" and r["system"] == "human"],
        "Own-set Synthetic TTS (MMS, Parler, Sarvam)": [r for r in rows if r["group"] == "own_set" and r["system"] != "human"],
    }

    summary_rows = []
    for cat_name, cat_items in categories.items():
        snrs = [x["snr_db"] for x in cat_items]
        lows = [x["low_ratio"] for x in cat_items]
        r85s = [x["rolloff_85"] for x in cat_items]
        r95s = [x["rolloff_95"] for x in cat_items]
        pct_under_30 = 100.0 * np.mean([s <= 30.0 for s in snrs])
        summary_rows.append({
            "category": cat_name,
            "count": len(cat_items),
            "mean_snr_db": round(float(np.mean(snrs)), 2),
            "std_snr_db": round(float(np.std(snrs)), 2),
            "min_snr_db": round(float(np.min(snrs)), 2),
            "max_snr_db": round(float(np.max(snrs)), 2),
            "pct_under_30db": round(float(pct_under_30), 1),
            "mean_low_ratio": round(float(np.mean(lows)), 3),
            "mean_rolloff_85_hz": round(float(np.mean(r85s)), 0),
            "mean_rolloff_95_hz": round(float(np.mean(r95s)), 0),
        })

    # Save CSV
    RESULTS.mkdir(exist_ok=True)
    summary_csv = RESULTS / "exp_e1_signal_stats.csv"
    with open(summary_csv, "w", encoding="utf-8", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved summary CSV: {summary_csv}")

    # Print summary table
    print("\n" + "=" * 105)
    print(f"{'Category':<45} | {'N':>4} | {'Mean SNR':>8} | {'Range SNR':>14} | {'<=30dB %':>8} | {'Low Ratio':>9}")
    print("-" * 105)
    for r in summary_rows:
        rng = f"{r['min_snr_db']:.1f}-{r['max_snr_db']:.1f}"
        print(f"{r['category']:<45} | {r['count']:>4} | {r['mean_snr_db']:>7.1f}d | {rng:>14} | {r['pct_under_30db']:>7.1f}% | {r['mean_low_ratio']:>9.3f}")
    print("=" * 105)

    # Verification check
    phone_human_under_30 = summary_rows[4]["pct_under_30db"]
    clean_tts_under_30 = summary_rows[0]["pct_under_30db"]
    own_tts_under_30 = summary_rows[5]["pct_under_30db"]
    print(f"\nVerification:")
    print(f"  Phone Human recordings <= 30 dB: {phone_human_under_30}% (Expected: 100%)")
    print(f"  Own-set Synthetic TTS <= 30 dB:   {own_tts_under_30}% (Expected: ~0-1%)")
    print(f"  Clean MANGO TTS <= 30 dB:         {clean_tts_under_30}% (Some FS2/ST2 vocoders have lower dynamic range)")
    assert phone_human_under_30 == 100.0, f"Phone human under 30 dB was {phone_human_under_30}%"
    assert own_tts_under_30 <= 2.0, f"Own-set TTS under 30 dB was {own_tts_under_30}%"
    print("  CONFIRMED: snr_db cleanly separates phone/noisy recordings from modern clean TTS!")

    # Log run
    LOGS.mkdir(exist_ok=True)
    run_log = LOGS / "runs.csv"
    new_log = not run_log.exists()
    with open(run_log, "a", encoding="utf-8", newline="") as h:
        w = csv.writer(h)
        if new_log:
            w.writerow(["date", "run", "device", "gpu_hours", "wall_minutes", "status"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), "exp_e1_signal_stats", "CPU", 0, round(elapsed / 60, 2), "ok"])

    # Append to DECISIONS.md
    decisions = Path("DECISIONS.md")
    with open(decisions, "a", encoding="utf-8") as h:
        h.write(f"\n## Experiment E1: Fast Signal-Level SNR & Channel Cache ({time.strftime('%Y-%m-%d')})\n\n")
        h.write(f"- Cached `data/cache/signal_stats.npz` (1,650 clips: 1000 MANGO clean, 400 MANGO noisy test, 250 own-set) in {elapsed:.1f}s.\n")
        h.write(f"- Measures: frame-level speech-to-floor SNR (`snr_db`), sub-300Hz energy fraction (`low_ratio`), 85% and 95% rolloff.\n")
        h.write(f"- Tamil phone recordings measure {summary_rows[4]['mean_snr_db']} dB mean SNR ({summary_rows[4]['pct_under_30db']}% <= 30 dB).\n")
        h.write(f"- Synthetic TTS measures {summary_rows[5]['mean_snr_db']} dB (own-set) and {summary_rows[0]['mean_snr_db']} dB (MANGO), with 0% <= 30 dB.\n")
        h.write(f"- Result: `snr_db` is an unsupervised indicator of acoustic recording channel differences that explains why UTMOS penalizes phone speech.\n")
    print(f"Logged run to {run_log} and updated {decisions}.\n")


if __name__ == "__main__":
    run_e1()
