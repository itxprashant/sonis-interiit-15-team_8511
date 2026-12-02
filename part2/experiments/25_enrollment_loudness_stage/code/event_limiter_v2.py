"""Event stage, version 2 (amplitude study, 2026-12-01): windows are compared with the median of the ENTIRE audio.

v1 (event_limiter.py) required a window to exceed both the 90th percentile of the preceding 2 s and the file's 90th percentile.
Here there is no local context and no percentile: a 50 ms window (10 ms hop) of the speech is an event when
    level - MEDIAN >= H           MEDIAN = median level of all speech windows of the whole file
(speech windows = within 30 dB of the clip's 95th-percentile window level). Neighbouring event windows (gaps <= 30 ms) form
one event; its reduction is the largest amount by which a window exceeds MEDIAN + CAP (a hard cap). The reduction is constant
over the event (padded by PAD), starts LOOKAHEAD before it, and is smoothed with an attack and a release time constant (same
gain-curve code as the phrase stage). Gain <= 1; written as 32-bit float at the original sample rate.

    <venv>/bin/python event_limiter_v2.py --src-dir dn_loudnessexa_v2 --out dn_spike_v2 [--H 10 --cap 7]
"""
import argparse
import csv
import statistics as st
from argparse import Namespace
from pathlib import Path

import numpy as np
import soundfile as sf

from event_limiter import WIN, groups, levels
from measure_levels import read
from phrase_limiter import CR, band_spread, reduction_curve

HERE = Path(__file__).parent


def analyse(x, sr):
    lvl, t0 = levels(x, sr)
    speech = lvl > np.percentile(lvl, 95) - 30
    if speech.sum() < 30:
        return None
    return dict(lvl=lvl, t0=t0, speech=speech, med=float(np.median(lvl[speech])))


def events_of(A, H, cap):
    out = []
    for a, b in groups(A["speech"] & (A["lvl"] - A["med"] >= H)):
        top = float(np.max(A["lvl"][a:b + 1]))
        out.append(dict(start=float(A["t0"][a]), end=float(A["t0"][b] + WIN), gr=max(0.0, top - (A["med"] + cap)), exc=top - A["med"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--H", type=float, default=10.0)
    ap.add_argument("--cap", type=float, default=7.0)
    ap.add_argument("--pad", type=float, default=0.02)
    ap.add_argument("--lookahead", type=float, default=0.025)
    ap.add_argument("--attack", type=float, default=0.008)
    ap.add_argument("--release", type=float, default=0.10)
    a = ap.parse_args()
    out = HERE / a.out
    out.mkdir(exist_ok=True)

    per = {}
    for p in sorted((HERE / a.src_dir).glob("*.wav")):
        x, sr = read(p)
        per[p.stem] = (x, sr, analyse(x, sr))
    ok = {k: v for k, v in per.items() if v[2] is not None}
    ex = np.concatenate([(v[2]["lvl"] - v[2]["med"])[v[2]["speech"]] for v in ok.values()])
    print(f"{len(per)} files, {len(ok)} analysable; {len(ex)} speech windows of 50 ms")
    print("window level minus the whole-file median: " + "  ".join(f"p{q}: {np.percentile(ex, q):+.1f}" for q in (50, 90, 99, 99.5, 99.9)) + f"  max {ex.max():+.1f}")
    print("sweep (H above the whole-file median): events found, files affected")
    for H in (8, 9, 10, 11, 12):
        ev = {k: events_of(v[2], H, a.cap) for k, v in ok.items()}
        print(f"  H={H:<2}: {sum(len(e) for e in ev.values()):3d} events in {sum(bool(e) for e in ev.values()):2d} of {len(ok)} files")

    na = Namespace(lookahead=a.lookahead, attack=a.attack, release=a.release)
    allev, spread, onset, touched, slope, before, after = [], [], [], [], [], 0, 0
    for k, (x, sr, A) in per.items():
        y, evs = x, []
        if A is not None:
            evs = [e for e in events_of(A, a.H, a.cap) if e["gr"] > 0]
            if evs:
                na.sr = sr
                rows = [dict(start=max(0.0, e["start"] - a.pad), end=min(len(x) / sr, e["end"] + a.pad), gr=e["gr"]) for e in evs]
                s = reduction_curve(len(x), rows, na)
                gr = np.interp(np.arange(len(x)) / sr * CR, np.arange(len(s)), s)
                y = (x * 10 ** (-gr / 20)).astype(np.float32)
                lvy, _ = levels(y, sr)
                before += int((A["speech"] & (A["lvl"] - A["med"] >= a.H)).sum()); after += int((A["speech"] & (lvy - A["med"] >= a.H)).sum())
                touched.append(float(np.mean(gr >= 0.1))); slope.append(float(np.max(np.abs(np.diff(s)))))
                for e, r in zip(evs, rows):
                    onset.append(float(s[min(int(r["start"] * CR), len(s) - 1)] / e["gr"]))
                    spread.append(band_spread(x, y, sr, r["start"], r["end"]))
        sf.write(str(out / f"{k}.wav"), y, sr, subtype="FLOAT")
        for e in evs:
            allev.append(dict(speaker=k, start_s=round(e["start"], 3), end_s=round(e["end"], 3), dur_ms=round(1000 * (e["end"] - e["start"])),
                              excess_over_median_db=round(e["exc"], 1), gain_reduction_db=round(e["gr"], 2)))
    with open(HERE / f"{a.out}_events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["speaker", "start_s", "end_s", "dur_ms", "excess_over_median_db", "gain_reduction_db"])
        w.writeheader()
        w.writerows(allev)

    print(f"\nrendering with H={a.H} dB above the median, cap median+{a.cap} dB, look-ahead {a.lookahead*1000:.0f} ms, attack {a.attack*1000:.0f} ms, release {a.release*1000:.0f} ms")
    print(f"events: {len(allev)} in {len({e['speaker'] for e in allev})} files; wrote {len(per)} files to {out}")
    if allev:
        d = sorted(e["dur_ms"] for e in allev); g = sorted(e["gain_reduction_db"] for e in allev)
        print(f"event duration (ms): median {st.median(d):.0f}, max {max(d)};  reduction (dB): median {st.median(g):.1f}, max {max(g):.1f}; >= 3 dB: {sum(v >= 3 for v in g)}, >= 6 dB: {sum(v >= 6 for v in g)}")
        print(f"\n{'speaker':18} {'span (s)':>13} {'dur ms':>6} {'over median':>11} {'GR dB':>6}")
        for e in sorted(allev, key=lambda e: -e["gain_reduction_db"])[:14]:
            print(f"{e['speaker']:18} {e['start_s']:6.2f}-{e['end_s']:5.2f} {e['dur_ms']:6d} {e['excess_over_median_db']:+11.1f} {e['gain_reduction_db']:6.2f}")
        sp = [v for v in spread if v == v]
        print("\nchecks on the processed files:")
        print(f"  speech windows above median + {a.H:g} dB, in the files that have events: {before} before, {after} after")
        print(f"  audio touched (> 0.1 dB), per processed file: median {100*st.median(touched):.1f}%, max {100*max(touched):.1f}%")
        print(f"  steepest gain change: median {st.median(slope):.3f} dB/ms, max {max(slope):.3f} dB/ms")
        print(f"  spectral-shape change inside events (events >= 85 ms, n={len(sp)}): median {st.median(sp) if sp else float('nan'):.2f} dB, max {max(sp) if sp else float('nan'):.2f} dB")
        print(f"  share of the planned reduction reached at the event onset: mean {100*np.mean(onset):.0f}%, min {100*min(onset):.0f}%")


if __name__ == "__main__":
    main()
