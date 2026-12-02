"""Phrase-level loud-phrase limiter for the dev enrollments (amplitude study, 2026-12-01; design by the team).

1. Phrases: runs of speech frames (20 ms frames, 10 ms hop; speech = within SPEECH_DB of the clip's 95th-percentile frame
   level) separated by pauses of at least MIN_PAUSE; runs shorter than MIN_LEN are dropped.
2. Phrase loudness: BS.1770 integrated LUFS of each phrase segment (pyloudnorm; a segment under 0.4 s has none).
3. Reference M: median LUFS of the phrases that last at least REF_MIN_DUR (short fragments read about 6 dB low and would
   pull the median down); a file needs at least 3 such phrases, otherwise it is left untouched.
4. A phrase is loud when LUFS - M > T. Its gain reduction is (LUFS - M - T) * (1 - 1/ratio) dB, constant over the phrase.
5. Gain curve at a 1 kHz control rate: the per-phrase reduction, starting LOOKAHEAD before the phrase onset (inside the
   preceding pause; the phrase end is not moved, so the release starts at the end of the phrase), smoothed in dB with an
   attack time constant (reduction increasing) and a release time constant (reduction decreasing), interpolated to the
   sample rate. The smoothed state starts at the first target, so a phrase at the start of the file is attenuated from
   sample 0. LOOKAHEAD = 75 ms = 3 attack time constants, by which the gain has reached 95 % of its target at the onset.
6. y = gain * x, written as 32-bit float at the original sample rate. No resampling, cutting or boosting (gain <= 1).

Checks printed: what share of the audio is touched (> 0.1 dB), the steepest gain change (dB per ms), the spectral-shape
change inside flagged phrases (band-wise ratio of processed to original energy: max - min over bands), how much of the
planned reduction is reached at the phrase onset, the residual reduction when the next phrase starts, and the file's
integrated loudness before and after.

    <venv>/bin/python phrase_limiter.py [--T 3 --ratio 3 --attack 0.025 --release 0.25 --lookahead 0.075]
"""
import argparse
import csv
import glob
import statistics as st
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

from measure_levels import frame_db, read

HERE = Path(__file__).parent
AUDIO = HERE.parent / "pause_study" / "audio" / "longest"
OUT = HERE / "enroll_phr"
CR = 1000.0                         # control rate, Hz
BANDS = [0, 250, 500, 1000, 2000, 4000, 8000]


def find_phrases(fd, speech_db, min_pause, min_len, hop=0.01):
    sp = fd > np.percentile(fd, 95) - speech_db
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
        if merged and (r[0] - merged[-1][1]) * hop < min_pause:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(a * hop, b * hop + hop) for a, b in merged if (b - a) * hop >= min_len]


def lufs(meter, seg, sr):
    if len(seg) < int(0.4 * sr) + 1:
        return float("nan")
    try:
        v = float(meter.integrated_loudness(seg))
    except Exception:
        return float("nan")
    return v if np.isfinite(v) else float("nan")


def analyse(x, sr, a):
    meter = pyln.Meter(sr)
    rows = []
    for k, (s, e) in enumerate(find_phrases(frame_db(x, sr), a.speech_db, a.min_pause, a.min_len)):
        e = min(e, len(x) / sr)
        rows.append(dict(i=k, start=s, end=e, dur=e - s, lufs=lufs(meter, x[int(s * sr):int(e * sr)], sr)))
    ref = [r["lufs"] for r in rows if r["dur"] >= a.ref_min_dur and r["lufs"] == r["lufs"]]
    return rows, (float(np.median(ref)) if len(ref) >= 3 else None), meter


def reduction_curve(n, rows, a):
    nc = int(np.ceil(n / a.sr * CR)) + 2
    target = np.zeros(nc)
    for r in rows:
        if r["gr"] > 0:
            lo = max(0, int((r["start"] - a.lookahead) * CR))      # look-ahead: the reduction begins before the onset
            hi = int(np.ceil(r["end"] * CR)) + 1                    # the end is not moved
            target[lo:hi] = np.maximum(target[lo:hi], r["gr"])
    aa, ar = 1 - np.exp(-1 / (a.attack * CR)), 1 - np.exp(-1 / (a.release * CR))
    s, cur = np.zeros(nc), float(target[0])                         # start at the first target (a phrase at sample 0)
    for k in range(nc):
        cur += (aa if target[k] > cur else ar) * (target[k] - cur)
        s[k] = cur
    return s


def band_spread(x, y, sr, s, e):
    """Max - min over bands of the processed/original energy ratio (dB) inside [s, e] seconds."""
    xs, ys = x[int(s * sr):int(e * sr)], y[int(s * sr):int(e * sr)]
    n = 1024
    if len(xs) < 2 * n:
        return float("nan")
    w = np.hanning(n)
    fx = np.array([np.abs(np.fft.rfft(xs[i:i + n] * w)) ** 2 for i in range(0, len(xs) - n, n // 2)]).sum(0)
    fy = np.array([np.abs(np.fft.rfft(ys[i:i + n] * w)) ** 2 for i in range(0, len(ys) - n, n // 2)]).sum(0)
    f = np.fft.rfftfreq(n, 1 / sr)
    edges = BANDS + [sr / 2 + 1]
    r = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (f >= lo) & (f < hi)
        if fx[m].sum() > 1e-3 * fx.sum():
            r.append(10 * np.log10(fy[m].sum() / fx[m].sum()))
    return max(r) - min(r) if len(r) > 1 else float("nan")


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--T", type=float, default=3.0)
    ap.add_argument("--ratio", type=float, default=3.0)
    ap.add_argument("--attack", type=float, default=0.025)
    ap.add_argument("--release", type=float, default=0.25)
    ap.add_argument("--lookahead", type=float, default=0.075)
    ap.add_argument("--speech-db", type=float, default=30.0)
    ap.add_argument("--min-pause", type=float, default=0.15)
    ap.add_argument("--min-len", type=float, default=0.15)
    ap.add_argument("--ref-min-dur", type=float, default=1.0)
    ap.add_argument("--out", default="enroll_phr", help="output folder name inside amp_study; the events CSV is "
                    "phrase_events.csv for enroll_phr, else <out>_events.csv. --ratio inf = a hard cap at the threshold")
    ap.add_argument("--src-dir", default=None, help="process every *.wav in this folder instead of the 24 dev enrollments")
    a = ap.parse_args()
    OUT = HERE / a.out
    OUT.mkdir(exist_ok=True)

    files, seen = [], set()
    if a.src_dir:
        files = [(Path(p).stem, p) for p in sorted(glob.glob(str(Path(a.src_dir) / "*.wav")))]
    else:
        for p in sorted(glob.glob(str(AUDIO / "*" / "*__1_enrollment_*.wav"))):
            spk = Path(p).name.split("__1_enrollment_")[0]
            if spk not in seen:
                seen.add(spk)
                files.append((spk, p))

    per, allrows = {}, []
    for spk, p in files:
        x, sr = read(p)
        rows, M, meter = analyse(x, sr, a)
        per[spk] = (x, sr, rows, M, meter)

    pooled = [r["lufs"] - M for spk, (x, sr, rows, M, m) in per.items() if M is not None
              for r in rows if r["dur"] >= 1.0 and r["lufs"] == r["lufs"]]
    skipped = [spk for spk, v in per.items() if v[3] is None]
    nph = sum(len(v[2]) for v in per.values())
    print(f"{len(files)} enrollments, {nph} phrases; {len(skipped)} files skipped (fewer than 3 phrases of >= {a.ref_min_dur:.0f} s): "
          f"{len(files)-len(skipped)} processed")
    pooled = np.array(pooled)
    print(f"phrase LUFS minus the file's median (phrases >= 1 s, n={len(pooled)}): " + "  ".join(f"p{q}: {np.percentile(pooled, q):+.1f}" for q in (5, 25, 50, 75, 90, 95)) + f"  max {pooled.max():+.1f}")
    print("threshold sweep (phrases with a valid LUFS, any length):")
    for T in (2, 3, 4, 6):
        n = f = 0
        for spk, (x, sr, rows, M, m) in per.items():
            if M is None:
                continue
            k = sum(r["lufs"] == r["lufs"] and r["lufs"] - M > T for r in rows)
            n += k
            f += k > 0
        print(f"  T = +{T} dB: {n} phrases flagged in {f} of {len(files)-len(skipped)} files")

    print(f"\nrendering with T={a.T}, ratio {a.ratio}:1, attack {a.attack*1000:.0f} ms, look-ahead {a.lookahead*1000:.0f} ms, release {a.release*1000:.0f} ms")
    flagged, untouched, slope, spread, onset, resid, dl = [], [], [], [], [], [], []
    for spk, (x, sr, rows, M, meter) in per.items():
        a.sr = sr
        for r in rows:
            r["gr"] = max(0.0, (r["lufs"] - M - a.T) * (1 - 1 / a.ratio)) if (M is not None and r["lufs"] == r["lufs"]) else 0.0
        if M is None or not any(r["gr"] > 0 for r in rows):
            y = x
        else:
            s = reduction_curve(len(x), rows, a)
            gr = np.interp(np.arange(len(x)) / sr * CR, np.arange(len(s)), s)
            y = (x * 10 ** (-gr / 20)).astype(np.float32)
            untouched.append(float(np.mean(gr < 0.1)))
            slope.append(float(np.max(np.abs(np.diff(s)))))
            dl.append(lufs(meter, y, sr) - lufs(meter, x, sr))
            for r in rows:
                if r["gr"] <= 0:
                    continue
                onset.append(float(s[min(int(r["start"] * CR), len(s) - 1)] / r["gr"]))
                nxt = [q for q in rows if q["start"] > r["end"]]
                if nxt:
                    resid.append(float(s[min(int(nxt[0]["start"] * CR), len(s) - 1)]))
                spread.append(band_spread(x, y, sr, r["start"], r["end"]))
                r["after"] = lufs(meter, y[int(r["start"] * sr):int(r["end"] * sr)], sr)
                flagged.append((spk, r, M))
        sf.write(str(OUT / f"{spk}.wav"), y, sr, subtype="FLOAT")
        for r in rows:
            allrows.append(dict(speaker=spk, phrase=r["i"], start_s=round(r["start"], 2), end_s=round(r["end"], 2), dur_s=round(r["dur"], 2),
                                lufs=round(r["lufs"], 1) if r["lufs"] == r["lufs"] else "", ref_median=round(M, 1) if M is not None else "",
                                excess_db=round(r["lufs"] - M, 1) if (M is not None and r["lufs"] == r["lufs"]) else "",
                                gain_reduction_db=round(r.get("gr", 0.0), 2)))
    with open(HERE / ("phrase_events.csv" if a.out == "enroll_phr" else f"{a.out}_events.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)

    print(f"flagged phrases: {len(flagged)} in {len({f[0] for f in flagged})} files; wrote {len(files)} files to {OUT}")
    print(f"\n{'speaker':18} {'phrase':>6} {'span (s)':>13} {'LUFS':>6} {'median':>6} {'excess':>6} {'GR dB':>5} {'after':>6}")
    for spk, r, M in sorted(flagged, key=lambda t: -t[1]["gr"])[:14]:
        print(f"{spk:18} {r['i']:6d} {r['start']:6.2f}-{r['end']:5.2f} {r['lufs']:6.1f} {M:6.1f} {r['lufs']-M:+6.1f} {r['gr']:5.2f} {r['after']:6.1f}")
    if flagged:
        sp = [v for v in spread if v == v]
        print("\nchecks on the processed files:")
        print(f"  audio touched (> 0.1 dB of reduction), per processed file: median {100*(1-st.median(untouched)):.1f}% of the duration, max {100*(1-min(untouched)):.1f}%")
        print(f"  steepest gain change: median {st.median(slope):.3f} dB/ms, max {max(slope):.3f} dB/ms")
        print(f"  spectral-shape change inside flagged phrases (max - min band ratio): median {st.median(sp):.2f} dB, max {max(sp):.2f} dB")
        print(f"  share of the planned reduction reached at the phrase onset: mean {100*np.mean(onset):.0f}%, min {100*min(onset):.0f}%")
        print(f"  residual reduction when the next phrase starts: mean {np.mean(resid):.2f} dB, max {max(resid):.2f} dB (n={len(resid)})")
        print(f"  file integrated loudness change: median {st.median(dl):+.2f} dB, min {min(dl):+.2f} dB")


if __name__ == "__main__":
    main()
