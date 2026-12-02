"""Phrase stage, version 2 (amplitude study, 2026-12-01): the reference is the median loudness of the ENTIRE audio.

v1 (phrase_limiter.py) compared each phrase's integrated LUFS with the median of the file's phrases of at least 1 s, and
skipped files with fewer than 3 of them. Here the reference M is the median of the BS.1770 momentary loudness (K-weighted,
400 ms windows, 75 % overlap) over ALL speech windows of the whole file (a window is speech when at least SPEECH_FRAC of its
10 ms frames are speech frames). A phrase is measured with the same statistic: the median momentary loudness of the windows
centred inside it. Like is compared with like, and a file only needs MIN_WINDOWS speech windows, not 3 long phrases.

Everything else is as in v1: phrases = speech runs separated by pauses of at least MIN_PAUSE; a phrase is loud when
level - M > T; reduction = (level - M - T) * (1 - 1/ratio) dB (ratio inf = a hard cap at M + T), constant over the phrase; gain
curve at 1 kHz: the reduction starts LOOKAHEAD before the phrase onset, smoothed with an attack and a release time constant;
the gain starts at its first target; gain <= 1; written as 32-bit float at the original sample rate.

    <venv>/bin/python phrase_limiter_v2.py --src-dir dn_src/denoised --out dn_loudnessexa_v2 [--T 2 --ratio inf]
"""
import argparse
import csv
import statistics as st
from argparse import Namespace
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

from measure_levels import frame_db, read
from phrase_limiter import CR, band_spread, find_phrases, reduction_curve

HERE = Path(__file__).parent


def momentary(x, sr, meter, win=0.4, hop=0.1):
    """BS.1770 momentary loudness: K-weighted mean square over 400 ms windows, 100 ms hop -> (LUFS array, centre times)."""
    y = x.astype(np.float64)
    for _, f in meter._filters.items():
        y = f.apply_filter(y)
    w, h = int(win * sr), int(hop * sr)
    n = max(0, 1 + (len(y) - w) // h)
    c = np.concatenate([[0.0], np.cumsum(y ** 2)])
    s = np.arange(n) * h
    return -0.691 + 10 * np.log10(np.maximum((c[s + w] - c[s]) / w, 1e-12)), (s + w / 2) / sr


def span_median(L, tc, s, e):
    sel = L[(tc >= s) & (tc <= e)]
    return float(np.median(sel)) if len(sel) else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--ratio", type=float, default=float("inf"))
    ap.add_argument("--attack", type=float, default=0.025)
    ap.add_argument("--release", type=float, default=0.25)
    ap.add_argument("--lookahead", type=float, default=0.075)
    ap.add_argument("--speech-db", type=float, default=30.0)
    ap.add_argument("--min-pause", type=float, default=0.15)
    ap.add_argument("--min-len", type=float, default=0.15)
    ap.add_argument("--speech-frac", type=float, default=0.7)
    ap.add_argument("--min-windows", type=int, default=5)
    a = ap.parse_args()
    out = HERE / a.out
    out.mkdir(exist_ok=True)

    per = {}
    for p in sorted((HERE / a.src_dir).glob("*.wav")):
        x, sr = read(p)
        meter = pyln.Meter(sr)
        fd = frame_db(x, sr)
        sp = fd > np.percentile(fd, 95) - a.speech_db
        L, tc = momentary(x, sr, meter)
        speech = np.array([sp[a0:a0 + 40].mean() >= a.speech_frac for a0 in (int(round((t - 0.2) / 0.01)) for t in tc)])
        M = float(np.median(L[speech])) if speech.sum() >= a.min_windows else None
        rows = []
        for k, (s, e) in enumerate(find_phrases(fd, a.speech_db, a.min_pause, a.min_len)):
            e = min(e, len(x) / sr)
            rows.append(dict(i=k, start=s, end=e, dur=e - s, lufs=span_median(L, tc, s, e)))
        per[p.stem] = (x, sr, rows, M, meter)

    nM = sum(v[3] is not None for v in per.values())
    ex = np.array([r["lufs"] - v[3] for v in per.values() if v[3] is not None for r in v[2] if r["lufs"] == r["lufs"]])
    print(f"{len(per)} files, {sum(len(v[2]) for v in per.values())} phrases; {len(per) - nM} files without a reference (< {a.min_windows} speech windows)")
    print(f"phrase loudness minus the whole-file median (n={len(ex)}): " + "  ".join(f"p{q}: {np.percentile(ex, q):+.1f}" for q in (5, 25, 50, 75, 90, 95)) + f"  max {ex.max():+.1f}")
    print("threshold sweep (phrases above the whole-file median by more than T):")
    for T in (0, 1, 2, 3, 4, 6):
        n = f = 0
        for x, sr, rows, M, meter in per.values():
            if M is None:
                continue
            k = sum(r["lufs"] == r["lufs"] and r["lufs"] - M > T for r in rows)
            n += k; f += k > 0
        print(f"  T = +{T} dB: {n} phrases flagged in {f} of {nM} files")

    print(f"\nrendering with T={a.T}, ratio {a.ratio}:1, attack {a.attack*1000:.0f} ms, look-ahead {a.lookahead*1000:.0f} ms, release {a.release*1000:.0f} ms")
    flagged, touched, slope, spread, onset, resid, dl, allrows = [], [], [], [], [], [], [], []
    for spk, (x, sr, rows, M, meter) in per.items():
        for r in rows:
            ok = M is not None and r["lufs"] == r["lufs"]
            r["gr"] = max(0.0, (r["lufs"] - M - a.T) * (1 - 1 / a.ratio)) if ok else 0.0
        y = x
        if any(r["gr"] > 0 for r in rows):
            na = Namespace(sr=sr, lookahead=a.lookahead, attack=a.attack, release=a.release)
            s = reduction_curve(len(x), rows, na)
            gr = np.interp(np.arange(len(x)) / sr * CR, np.arange(len(s)), s)
            y = (x * 10 ** (-gr / 20)).astype(np.float32)
            Ly, tcy = momentary(y, sr, meter)
            touched.append(float(np.mean(gr < 0.1))); slope.append(float(np.max(np.abs(np.diff(s)))))
            dl.append(meter.integrated_loudness(y) - meter.integrated_loudness(x))
            for r in rows:
                if r["gr"] <= 0:
                    continue
                onset.append(float(s[min(int(r["start"] * CR), len(s) - 1)] / r["gr"]))
                nxt = [q for q in rows if q["start"] > r["end"]]
                if nxt:
                    resid.append(float(s[min(int(nxt[0]["start"] * CR), len(s) - 1)]))
                spread.append(band_spread(x, y, sr, r["start"], r["end"]))
                r["after"] = span_median(Ly, tcy, r["start"], r["end"])
                flagged.append((spk, r, M))
        sf.write(str(out / f"{spk}.wav"), y, sr, subtype="FLOAT")
        for r in rows:
            ok = M is not None and r["lufs"] == r["lufs"]
            allrows.append(dict(speaker=spk, phrase=r["i"], start_s=round(r["start"], 2), end_s=round(r["end"], 2), dur_s=round(r["dur"], 2),
                                level_db=round(r["lufs"], 1) if r["lufs"] == r["lufs"] else "", ref_median_db=round(M, 1) if M is not None else "",
                                excess_db=round(r["lufs"] - M, 1) if ok else "", gain_reduction_db=round(r["gr"], 2)))
    with open(HERE / f"{a.out}_events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)

    print(f"flagged phrases: {len(flagged)} in {len({f[0] for f in flagged})} files; wrote {len(per)} files to {out}")
    if flagged:
        print(f"\n{'speaker':18} {'phrase':>6} {'span (s)':>13} {'level':>6} {'median':>6} {'excess':>6} {'GR dB':>5} {'after':>6}")
        for spk, r, M in sorted(flagged, key=lambda t: -t[1]["gr"])[:14]:
            print(f"{spk:18} {r['i']:6d} {r['start']:6.2f}-{r['end']:5.2f} {r['lufs']:6.1f} {M:6.1f} {r['lufs']-M:+6.1f} {r['gr']:5.2f} {r['after']:6.1f}")
        sp = [v for v in spread if v == v]
        print("\nchecks on the processed files:")
        print(f"  audio touched (> 0.1 dB), per processed file: median {100*(1-st.median(touched)):.1f}%, max {100*(1-min(touched)):.1f}%")
        print(f"  steepest gain change: median {st.median(slope):.3f} dB/ms, max {max(slope):.3f} dB/ms")
        print(f"  spectral-shape change inside flagged phrases: median {st.median(sp):.2f} dB, max {max(sp):.2f} dB")
        print(f"  share of the planned reduction reached at the phrase onset: mean {100*np.mean(onset):.0f}%, min {100*min(onset):.0f}%")
        print(f"  residual reduction when the next phrase starts: mean {np.mean(resid):.2f} dB, max {max(resid):.2f} dB (n={len(resid)})")
        print(f"  file integrated loudness change: median {st.median(dl):+.2f} dB, min {min(dl):+.2f} dB")


if __name__ == "__main__":
    main()
