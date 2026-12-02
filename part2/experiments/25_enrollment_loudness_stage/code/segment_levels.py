"""Loudness variation INSIDE each dev enrollment (amplitude study, 2026-12-01).

Phrases = runs of speech frames separated by pauses of at least MIN_PAUSE; speech frames are those within SPEECH_DB of
the clip's 95th-percentile frame level (20 ms frames, 10 ms hop); runs shorter than MIN_LEN are dropped. A phrase's level is
its active-speech RMS in dB (power mean over its speech frames). Reported per file:
  n_phr, speech_s, med_dur_s     phrase count, speech time, median phrase length
  lvl_std, lvl_range             spread of phrase levels in dB (std, max - min)
  off3                           share of phrases more than 3 dB from the file's median phrase level
  drift_db_per_10s               slope of phrase level against time
  gap_db                         95th - 5th percentile frame level: how far speech sits above the noise floor
  max_step_db                    largest level change between consecutive phrases

    <venv>/bin/python segment_levels.py
"""
import csv
import glob
import statistics as st
from pathlib import Path

import numpy as np

from measure_levels import frame_db, read

HERE = Path(__file__).parent
AUDIO = HERE.parent / "pause_study" / "audio" / "longest"
SPEECH_DB, MIN_PAUSE, MIN_LEN, HOP = 30.0, 0.2, 0.15, 0.01


def phrases(fd):
    sp = fd > np.percentile(fd, 95) - SPEECH_DB
    runs, i = [], 0
    while i < len(sp):
        if sp[i]:
            j = i
            while j < len(sp) and sp[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1
    merged = []
    for r in runs:
        if merged and (r[0] - merged[-1][1]) * HOP < MIN_PAUSE:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    out = []
    for a, b in merged:
        if (b - a) * HOP < MIN_LEN:
            continue
        seg, m = fd[a:b], sp[a:b]
        lvl = 10 * np.log10(np.mean(10 ** (seg[m] / 10))) if m.any() else float("nan")
        out.append(((a + b) / 2 * HOP, (b - a) * HOP, lvl))
    return out


def main():
    rows, seen, allp = [], set(), []
    for p in sorted(glob.glob(str(AUDIO / "*" / "*__1_enrollment_*.wav"))):
        spk = Path(p).name.split("__1_enrollment_")[0]
        if spk in seen:
            continue
        seen.add(spk)
        x, sr = read(p)
        fd = frame_db(x, sr)
        ph = phrases(fd)
        t = np.array([q[0] for q in ph]); d = np.array([q[1] for q in ph]); l = np.array([q[2] for q in ph])
        med = float(np.median(l))
        allp += [(spk, dd, ll - med) for dd, ll in zip(d, l)]
        rows.append(dict(speaker=spk, n_phr=len(ph), speech_s=round(float(d.sum()), 1), med_dur_s=round(float(np.median(d)), 2),
                         lvl_std=round(float(np.std(l)), 2), lvl_range=round(float(l.max() - l.min()), 1),
                         off3=round(float(np.mean(np.abs(l - med) > 3)), 2),
                         drift_db_per_10s=round(float(np.polyfit(t, l, 1)[0] * 10), 2) if len(ph) > 2 else float("nan"),
                         gap_db=round(float(np.percentile(fd, 95) - np.percentile(fd, 5)), 1),
                         max_step_db=round(float(np.max(np.abs(np.diff(l)))), 1) if len(ph) > 1 else 0.0))
    with open(HERE / "segment_levels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    g = lambda k: [r[k] for r in rows]
    print(f"{len(rows)} enrollments, {sum(g('n_phr'))} phrases (median {st.median(g('n_phr'))} per file, median phrase {st.median(g('med_dur_s')):.2f} s)")
    print(f"phrase-level std per file: median {st.median(g('lvl_std')):.2f} dB, max {max(g('lvl_std')):.2f};  range per file: median {st.median(g('lvl_range')):.1f} dB, max {max(g('lvl_range')):.1f}")
    print(f"files with phrase-level std > 2 dB: {sum(s > 2 for s in g('lvl_std'))};  > 3 dB: {sum(s > 3 for s in g('lvl_std'))}")
    dev = np.array([a[2] for a in allp])
    print(f"phrases more than 3 dB from their file's median: {100*np.mean(np.abs(dev) > 3):.1f}%;  more than 6 dB: {100*np.mean(np.abs(dev) > 6):.1f}%")
    print(f"largest step between consecutive phrases: median {st.median(g('max_step_db')):.1f} dB, max {max(g('max_step_db')):.1f}")
    dr = [abs(v) for v in g("drift_db_per_10s") if v == v]
    print(f"drift over time: median |slope| {st.median(dr):.2f} dB per 10 s, max {max(dr):.2f}")
    print(f"speech-to-noise-floor gap (p95 - p5): min {min(g('gap_db')):.0f}  median {st.median(g('gap_db')):.0f}  max {max(g('gap_db')):.0f} dB;  files under 25 dB: {sum(v < 25 for v in g('gap_db'))}")
    dur = np.array([a[1] for a in allp])
    print(f"short phrases (<0.6 s, n={int((dur<0.6).sum())}) vs long (>=1.5 s, n={int((dur>=1.5).sum())}): mean deviation from file median "
          f"{dev[dur<0.6].mean():+.2f} dB vs {dev[dur>=1.5].mean():+.2f} dB;  corr(level deviation, log duration) = {np.corrcoef(dev, np.log(dur))[0,1]:.2f}")
    print("\nworst files by phrase-level std:")
    print(f"{'speaker':18} {'phr':>4} {'med dur':>7} {'std dB':>6} {'range':>5} {'off3':>5} {'drift/10s':>9} {'gap dB':>6} {'max step':>8}")
    for r in sorted(rows, key=lambda r: -r["lvl_std"])[:8]:
        print(f"{r['speaker']:18} {r['n_phr']:4d} {r['med_dur_s']:7.2f} {r['lvl_std']:6.2f} {r['lvl_range']:5.1f} {r['off3']:5.2f} {r['drift_db_per_10s']:9.2f} {r['gap_db']:6.1f} {r['max_step_db']:8.1f}")


if __name__ == "__main__":
    main()
