"""Final stage: restore the overall loudness (amplitude study, 2026-12-01).

The phrase stage and the event stage only lower the gain, and the denoising step had already removed energy, so the final files came
out quieter than the originals. This stage applies ONE constant gain to the output of the event stage so that the file's integrated
loudness (BS.1770 LUFS) is at least that of the ORIGINAL enrollment, then a look-ahead peak limiter at the original's peak ceiling (0.9)
so that nothing clips. The limiter lowers the loudness a little, so the gain is found by bisection: the smallest gain whose limited
result is not quieter than the original (never below the plain loudness difference; if the final is already at least as loud as the
original, the gain is 0 dB and nothing is lowered).

Limiter: required gain need[n] = min(1, ceiling / |y[n]|); a sliding minimum over +-LOOKAHEAD, then a moving average of the same width
(so the smoothed gain never exceeds need[n]), then a release (the gain falls at once and recovers with time constant RELEASE).
Peak after limiting <= ceiling by construction (checked).

Checks printed per file and in total: loudness before / after, the gain against the headroom, limiter use, and the share of 400 ms
speech windows in which the final is at least as loud as the original (segment by segment).

    <venv>/bin/python makeup.py [--src dn_spike_v3 --out dn_final_v4]
"""
import argparse
import csv
import statistics as st
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from measure_levels import frame_db, read
from phrase_limiter_v2 import momentary

HERE = Path(__file__).parent


def limit(y, sr, ceiling, lookahead=0.005, release=0.05):
    """Look-ahead peak limiter -> (limited signal, per-sample gain)."""
    need = np.minimum(1.0, ceiling / np.maximum(np.abs(y).astype(np.float64), 1e-12))
    if need.min() >= 1.0:
        return y, np.ones(len(y))
    half = max(1, int(round(lookahead * sr)))
    g = uniform_filter1d(minimum_filter1d(need, size=2 * half + 1, mode="nearest"), size=2 * half + 1, mode="nearest")
    ar = 1 - np.exp(-1 / (release * sr))
    out, prev = np.empty_like(g), 1.0
    for n in range(len(g)):
        r = prev + (1.0 - prev) * ar
        prev = g[n] if g[n] < r else r
        out[n] = prev
    return (y * out).astype(np.float32), out


def speech_mask(x, sr, tc):
    sp = frame_db(x, sr) > np.percentile(frame_db(x, sr), 95) - 30
    return np.array([sp[a0:a0 + 40].mean() >= 0.7 for a0 in (int(round((t - 0.2) / 0.01)) for t in tc)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="dn_spike_v3")
    ap.add_argument("--out", default="dn_final_v4")
    ap.add_argument("--ceiling", type=float, default=0.9)
    ap.add_argument("--langs", default="hi,en")
    a = ap.parse_args()
    out = HERE / a.out
    out.mkdir(exist_ok=True)
    rows = []
    for p in sorted((HERE / "dn_src" / "original").glob("*.wav")):
        n = p.stem
        if n[:2] not in a.langs.split(","):
            continue
        xo, sr = read(p)
        xd, _ = read(HERE / "dn_src" / "denoised" / f"{n}.wav")
        xf, _ = read(HERE / a.src / f"{n}.wav")
        meter = pyln.Meter(sr)
        Lo, Ld, Lf = (meter.integrated_loudness(v) for v in (xo, xd, xf))
        peak_f = float(np.abs(xf).max())
        headroom = 20 * np.log10(a.ceiling / peak_f)
        G0 = max(0.0, Lo - Lf)

        def after(G):
            y, g = limit((xf * 10 ** (G / 20)).astype(np.float32), sr, a.ceiling)
            return y, g, meter.integrated_loudness(y)

        y, g, L = after(G0)
        G, reachable = G0, True
        if L < Lo - 1e-3:
            lo, hi = G0, G0 + 12.0
            y, g, L = after(hi)
            if L < Lo - 1e-3:
                reachable, G = False, hi
            else:
                for _ in range(14):
                    mid = (lo + hi) / 2
                    ym, gm, Lm = after(mid)
                    if Lm >= Lo - 1e-3:
                        hi, y, g, L = mid, ym, gm, Lm
                    else:
                        lo = mid
                G = hi
        assert float(np.abs(y).max()) <= a.ceiling + 1e-6, "limiter exceeded the ceiling"
        sf.write(str(out / f"{n}.wav"), y, sr, subtype="FLOAT")
        Lw_o, tc = momentary(xo, sr, meter)
        Lw_f, _ = momentary(y, sr, meter)
        m = speech_mask(xo, sr, tc)
        d = (Lw_f - Lw_o)[m]
        rows.append(dict(speaker=n, lufs_original=round(Lo, 2), lufs_denoised=round(Ld, 2), lufs_before_makeup=round(Lf, 2),
                         plain_gain_needed_db=round(G0, 2), headroom_db=round(headroom, 2), gain_applied_db=round(G, 2),
                         lufs_final=round(L, 2), change_vs_original_lu=round(L - Lo, 2), reachable=int(reachable),
                         peak_before_makeup=round(peak_f, 4), peak_final=round(float(np.abs(y).max()), 4),
                         limiter_needed=int(G > headroom + 0.01), limiter_max_reduction_db=round(float(-20 * np.log10(g.min())), 2),
                         limited_share_pct=round(100 * float(np.mean(g < 10 ** (-0.1 / 20))), 2),
                         windows_final_ge_original_pct=round(100 * float(np.mean(d >= 0)), 1),
                         windows_final_lower_by_3db_pct=round(100 * float(np.mean(d < -3)), 1), median_window_change_db=round(float(np.median(d)), 2)))
    with open(HERE / f"{a.out}_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} files -> {out}\n")
    print(f"{'speaker':17} {'LUFS orig':>9} {'before':>7} {'gain dB':>7} {'headroom':>8} {'limiter max GR':>14} {'LUFS final':>10} {'peak':>5} {'windows >= orig':>15} {'< orig-3dB':>10}")
    for r in rows:
        print(f"{r['speaker']:17} {r['lufs_original']:9.1f} {r['lufs_before_makeup']:7.1f} {r['gain_applied_db']:7.2f} {r['headroom_db']:8.2f} {r['limiter_max_reduction_db']:14.2f} "
              f"{r['lufs_final']:10.1f} {r['peak_final']:5.2f} {r['windows_final_ge_original_pct']:14.1f}% {r['windows_final_lower_by_3db_pct']:9.1f}%")
    ch = [r["change_vs_original_lu"] for r in rows]
    print(f"\nfinal loudness minus original: min {min(ch):+.2f} LU, median {st.median(ch):+.2f}, max {max(ch):+.2f};  files at least as loud as the original: {sum(c >= -0.001 for c in ch)} of {len(rows)};  target unreachable: {sum(not r['reachable'] for r in rows)}")
    print(f"gain applied: median {st.median(r['gain_applied_db'] for r in rows):.2f} dB, max {max(r['gain_applied_db'] for r in rows):.2f} dB;  needed the limiter (gain above the headroom): {sum(r['limiter_needed'] for r in rows)} of {len(rows)}")
    lim = [r for r in rows if r["limiter_needed"]]
    if lim:
        print(f"limiter use in those {len(lim)}: max gain reduction median {st.median(r['limiter_max_reduction_db'] for r in lim):.2f} dB, max {max(r['limiter_max_reduction_db'] for r in lim):.2f} dB; samples limited median {st.median(r['limited_share_pct'] for r in lim):.2f}%, max {max(r['limited_share_pct'] for r in lim):.2f}%")
    print(f"speech windows at least as loud as in the original: median per file {st.median(r['windows_final_ge_original_pct'] for r in rows):.1f}%;  windows more than 3 dB quieter: median {st.median(r['windows_final_lower_by_3db_pct'] for r in rows):.1f}%, max {max(r['windows_final_lower_by_3db_pct'] for r in rows):.1f}%")


if __name__ == "__main__":
    main()
