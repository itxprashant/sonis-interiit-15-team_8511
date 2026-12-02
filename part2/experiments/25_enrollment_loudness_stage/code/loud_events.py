"""Sudden loud events inside the dev enrollments (amplitude study, 2026-12-01).

Short-term level = power mean over 400 ms windows (hop 100 ms) of the 20 ms / 10 ms frame energies. A window counts as
speech when at least 70 % of its frames lie within 30 dB of the clip's 95th-percentile frame level. The reference is the
median level of the speech windows of the same file; the excursion of a window is its level minus that reference.

Reported: the excursion distribution of speech windows (normal speech), how many windows exceed +3 / +5 / +6 / +8 dB (and
fall below -6 dB), the fastest rise over 200 ms, and whether the file's peak sample lies in a window that is itself loud.

    <venv>/bin/python loud_events.py
"""
import csv
import glob
import statistics as st
from pathlib import Path

import numpy as np

from measure_levels import frame_db, read

HERE = Path(__file__).parent
AUDIO = HERE.parent / "pause_study" / "audio" / "longest"
WIN, HOPW = 40, 10          # frames: 400 ms window, 100 ms hop (frame hop 10 ms)


def main():
    rows, seen, pooled = [], set(), []
    for p in sorted(glob.glob(str(AUDIO / "*" / "*__1_enrollment_*.wav"))):
        spk = Path(p).name.split("__1_enrollment_")[0]
        if spk in seen:
            continue
        seen.add(spk)
        x, sr = read(p)
        fd = frame_db(x, sr)
        pw = 10 ** (fd / 10)
        speech = fd > np.percentile(fd, 95) - 30
        starts = np.arange(0, len(fd) - WIN + 1, HOPW)
        lvl = np.array([10 * np.log10(pw[s:s + WIN].mean()) for s in starts])
        valid = np.array([speech[s:s + WIN].mean() >= 0.7 for s in starts])
        ref = float(np.median(lvl[valid]))
        exc = lvl - ref
        rise = np.array([lvl[k + 2] - lvl[k] if valid[k] and valid[k + 2] else np.nan for k in range(len(lvl) - 2)])
        pk_frame = int(np.argmax(np.abs(x)) / (0.01 * sr))
        k = int(np.clip((pk_frame - WIN // 2) // HOPW, 0, len(lvl) - 1))
        pooled += list(exc[valid])
        e = exc[valid]
        rows.append(dict(speaker=spk, windows=int(valid.sum()), ref_dbfs=round(ref, 1), max_exc=round(float(e.max()), 1),
                         n_gt3=int((e > 3).sum()), n_gt6=int((e > 6).sum()), n_lt_m6=int((e < -6).sum()),
                         max_rise_200ms=round(float(np.nanmax(rise)), 1) if np.isfinite(rise).any() else float("nan"),
                         peak_window_exc=round(float(exc[k]), 1) if valid[k] else float("nan")))
    with open(HERE / "loud_events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    a = np.array(pooled)
    print(f"{len(rows)} enrollments, {len(a)} speech windows (400 ms)")
    print("excursion above the file's median level (dB): " + "  ".join(f"p{q}: {np.percentile(a, q):+.1f}" for q in (5, 25, 50, 75, 90, 95, 99, 99.9)) + f"  max {a.max():+.1f}")
    for t in (3, 5, 6, 8):
        files = sum(r["max_exc"] > t for r in rows)
        print(f"windows above +{t} dB: {int((a > t).sum()):4d} ({100*np.mean(a > t):.2f}%) in {files} of {len(rows)} files")
    print(f"windows below -6 dB: {int((a < -6).sum()):4d} ({100*np.mean(a < -6):.2f}%) in {sum(r['n_lt_m6'] > 0 for r in rows)} files")
    ra = [r["max_rise_200ms"] for r in rows if r["max_rise_200ms"] == r["max_rise_200ms"]]
    print(f"fastest rise within 200 ms: median over files {st.median(ra):.1f} dB, max {max(ra):.1f} dB")
    pe = [r["peak_window_exc"] for r in rows if r["peak_window_exc"] == r["peak_window_exc"]]
    print(f"window containing the file's peak sample: excursion median {st.median(pe):+.1f} dB, max {max(pe):+.1f}; above +3 dB in {sum(v > 3 for v in pe)} of {len(pe)} files")
    print(f"\n{'speaker':18} {'win':>4} {'ref dBFS':>8} {'max exc':>7} {'>+3':>4} {'>+6':>4} {'<-6':>4} {'rise/200ms':>10} {'peak win':>8}")
    for r in sorted(rows, key=lambda r: -r["max_exc"])[:6]:
        print(f"{r['speaker']:18} {r['windows']:4d} {r['ref_dbfs']:8.1f} {r['max_exc']:7.1f} {r['n_gt3']:4d} {r['n_gt6']:4d} {r['n_lt_m6']:4d} {r['max_rise_200ms']:10.1f} {r['peak_window_exc']:8.1f}")


if __name__ == "__main__":
    main()
