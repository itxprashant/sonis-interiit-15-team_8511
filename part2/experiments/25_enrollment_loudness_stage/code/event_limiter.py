"""Second stage: limiter for SUDDEN very loud events inside a phrase (amplitude study, 2026-12-01).

The phrase stage (phrase_limiter.py) reacts to the LUFS of whole phrases, so a loud event shorter than a phrase barely moves
it. This stage works on 50 ms energy windows (10 ms hop) and compares every window with its own context:

  speech windows : within 30 dB of the clip's 95th-percentile window level
  P90_file       : 90th percentile of the speech-window levels of the file
  P90_local(t)   : 90th percentile of the speech-window levels in the preceding CTX seconds (P90_file when fewer than 0.3 s)
  event window   : speech window with  level - P90_local >= S   AND   level - P90_file >= S2
                   ("sudden" = well above what the last seconds of speech reached; "very high" = well above the file's peaks)
Neighbouring event windows (gaps <= 30 ms) form one event. Its reduction is the largest amount by which a window exceeds
P90_file + CAP (a hard cap at P90_file + CAP, ratio infinity). The reduction is constant over the event (padded by PAD), starts
LOOKAHEAD before it, and is smoothed with an attack and a release time constant (same gain-curve code as phrase_limiter).
Gain <= 1 always; written as 32-bit float at the original sample rate.

Checks printed: pooled window-level distribution (what normal speech does at this scale), a sweep of (S, S2), events found,
the windows still above P90_file + 6 dB before and after, share of audio touched, steepest gain change, spectral-shape change
inside events, and how much of the planned reduction is reached at the event onset.

    <venv>/bin/python event_limiter.py [--src-dir dn_loudnessexa --out dn_spike --S 6 --S2 6 --cap 3]
"""
import argparse
import csv
import statistics as st
from argparse import Namespace
from pathlib import Path

import numpy as np
import soundfile as sf

from measure_levels import read
from phrase_limiter import CR, band_spread, reduction_curve

HERE = Path(__file__).parent
WIN, HOP, CTX_FRAMES, MIN_CTX = 0.05, 0.01, 200, 30


def levels(x, sr):
    w, h = int(WIN * sr), int(HOP * sr)
    n = max(1, 1 + (len(x) - w) // h)
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    st_ = np.arange(n) * h
    ms = (c[np.minimum(st_ + w, len(x))] - c[st_]) / w
    return 10 * np.log10(np.maximum(ms, 1e-12)), st_ / sr


def analyse(x, sr):
    lvl, t0 = levels(x, sr)
    speech = lvl > np.percentile(lvl, 95) - 30
    if speech.sum() < MIN_CTX:
        return None
    p90f = float(np.percentile(lvl[speech], 90))
    loc = np.empty(len(lvl))
    for k in range(len(lvl)):
        c = lvl[max(0, k - CTX_FRAMES):k][speech[max(0, k - CTX_FRAMES):k]]
        loc[k] = np.percentile(c, 90) if len(c) >= MIN_CTX else p90f
    return dict(lvl=lvl, t0=t0, speech=speech, p90f=p90f, loc=loc)


def groups(mask, max_gap=3):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > max_gap + 1)
    return list(zip(np.r_[idx[0], idx[cuts + 1]], np.r_[idx[cuts], idx[-1]]))


def events_of(A, S, S2, cap):
    m = A["speech"] & (A["lvl"] - A["loc"] >= S) & (A["lvl"] - A["p90f"] >= S2)
    out = []
    for a, b in groups(m):
        gr = float(np.max(A["lvl"][a:b + 1]) - (A["p90f"] + cap))
        out.append(dict(start=float(A["t0"][a]), end=float(A["t0"][b] + WIN), gr=max(0.0, gr),
                        exc_file=float(np.max(A["lvl"][a:b + 1]) - A["p90f"]), exc_local=float(np.max(A["lvl"][a:b + 1] - A["loc"][a:b + 1]))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", default="dn_loudnessexa")
    ap.add_argument("--out", default="dn_spike")
    ap.add_argument("--S", type=float, default=6.0)
    ap.add_argument("--S2", type=float, default=6.0)
    ap.add_argument("--cap", type=float, default=3.0)
    ap.add_argument("--pad", type=float, default=0.02)
    ap.add_argument("--lookahead", type=float, default=0.025)
    ap.add_argument("--attack", type=float, default=0.008)
    ap.add_argument("--release", type=float, default=0.10)
    a = ap.parse_args()
    out_dir = HERE / a.out
    out_dir.mkdir(exist_ok=True)

    per = {}
    for p in sorted((HERE / a.src_dir).glob("*.wav")):
        x, sr = read(p)
        per[p.stem] = (x, sr, analyse(x, sr))
    ok = {k: v for k, v in per.items() if v[2] is not None}
    ex_f = np.concatenate([v[2]["lvl"][v[2]["speech"]] - v[2]["p90f"] for v in ok.values()])
    ex_l = np.concatenate([(v[2]["lvl"] - v[2]["loc"])[v[2]["speech"]] for v in ok.values()])
    print(f"{len(per)} files, {len(ok)} analysable; {len(ex_f)} speech windows of 50 ms")
    pc = (50, 90, 99, 99.9)
    print("window level minus P90_file : " + "  ".join(f"p{q}: {np.percentile(ex_f, q):+.1f}" for q in pc) + f"  max {ex_f.max():+.1f}")
    print("window level minus P90_local: " + "  ".join(f"p{q}: {np.percentile(ex_l, q):+.1f}" for q in pc) + f"  max {ex_l.max():+.1f}")
    print("sweep (S vs local context, S2 vs file P90): events found, files affected")
    for S, S2 in ((4, 4), (6, 4), (6, 6), (8, 6), (8, 8), (10, 8)):
        ev = {k: events_of(v[2], S, S2, a.cap) for k, v in ok.items()}
        print(f"  S={S:<2} S2={S2:<2}: {sum(len(e) for e in ev.values()):3d} events in {sum(bool(e) for e in ev.values()):2d} of {len(ok)} files")

    na = Namespace(lookahead=a.lookahead, attack=a.attack, release=a.release)
    allev, spread, onset, touched, slope, before, after = [], [], [], [], [], 0, 0
    for k, (x, sr, A) in per.items():
        y, evs = x, []
        if A is not None:
            evs = [e for e in events_of(A, a.S, a.S2, a.cap) if e["gr"] > 0]
            if evs:
                na.sr = sr
                rows = [dict(start=max(0.0, e["start"] - a.pad), end=min(len(x) / sr, e["end"] + a.pad), gr=e["gr"]) for e in evs]
                s = reduction_curve(len(x), rows, na)
                gr = np.interp(np.arange(len(x)) / sr * CR, np.arange(len(s)), s)
                y = (x * 10 ** (-gr / 20)).astype(np.float32)
                lvy, _ = levels(y, sr)
                before += int((A["speech"] & (A["lvl"] - A["p90f"] >= 6)).sum())
                after += int((A["speech"] & (lvy - A["p90f"] >= 6)).sum())
                touched.append(float(np.mean(gr >= 0.1))); slope.append(float(np.max(np.abs(np.diff(s)))))
                for e, r in zip(evs, rows):
                    onset.append(float(s[min(int(r["start"] * CR), len(s) - 1)] / e["gr"]))
                    spread.append(band_spread(x, y, sr, r["start"], r["end"]))
        sf.write(str(out_dir / f"{k}.wav"), y, sr, subtype="FLOAT")
        for e in evs:
            allev.append(dict(speaker=k, start_s=round(e["start"], 3), end_s=round(e["end"], 3), dur_ms=round(1000 * (e["end"] - e["start"])),
                              excess_over_file_p90_db=round(e["exc_file"], 1), excess_over_local_p90_db=round(e["exc_local"], 1),
                              gain_reduction_db=round(e["gr"], 2)))
    with open(HERE / f"{a.out}_events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["speaker", "start_s", "end_s", "dur_ms", "excess_over_file_p90_db", "excess_over_local_p90_db", "gain_reduction_db"])
        w.writeheader()
        w.writerows(allev)

    print(f"\nrendering with S={a.S}, S2={a.S2}, cap P90_file+{a.cap} dB, look-ahead {a.lookahead*1000:.0f} ms, attack {a.attack*1000:.0f} ms, release {a.release*1000:.0f} ms")
    print(f"events: {len(allev)} in {len({e['speaker'] for e in allev})} files; wrote {len(per)} files to {out_dir}")
    if allev:
        d = sorted(e["dur_ms"] for e in allev); g = sorted(e["gain_reduction_db"] for e in allev)
        print(f"event duration (ms): median {st.median(d):.0f}, max {max(d)};  reduction (dB): median {st.median(g):.1f}, max {max(g):.1f}; reductions >= 3 dB: {sum(v >= 3 for v in g)}, >= 6 dB: {sum(v >= 6 for v in g)}")
        print(f"\n{'speaker':18} {'span (s)':>13} {'dur ms':>6} {'over file P90':>13} {'over local P90':>14} {'GR dB':>6}")
        for e in sorted(allev, key=lambda e: -e["gain_reduction_db"])[:14]:
            print(f"{e['speaker']:18} {e['start_s']:6.2f}-{e['end_s']:5.2f} {e['dur_ms']:6d} {e['excess_over_file_p90_db']:+13.1f} {e['excess_over_local_p90_db']:+14.1f} {e['gain_reduction_db']:6.2f}")
        sp = [v for v in spread if v == v]
        print("\nchecks on the processed files:")
        print(f"  speech windows above P90_file + 6 dB, in the files that have events: {before} before, {after} after")
        print(f"  audio touched (> 0.1 dB of reduction), per processed file: median {100*st.median(touched):.1f}%, max {100*max(touched):.1f}%")
        print(f"  steepest gain change: median {st.median(slope):.3f} dB/ms, max {max(slope):.3f} dB/ms")
        print(f"  spectral-shape change inside events (events >= 85 ms, n={len(sp)}): median {st.median(sp) if sp else float('nan'):.2f} dB, max {max(sp) if sp else float('nan'):.2f} dB")
        print(f"  share of the planned reduction reached at the event onset: mean {100*np.mean(onset):.0f}%, min {100*min(onset):.0f}%")


if __name__ == "__main__":
    main()
