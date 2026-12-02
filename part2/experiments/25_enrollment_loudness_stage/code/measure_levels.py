"""Loudness of the dev enrollments and of the outputs generated from them (amplitude study, 2026-12-01).

Reads pause_study/audio/longest (24 distinct enrollees x 40 sentences; raw / normalised-text outputs).

Per clip: peak and full-file RMS (dBFS), active-speech RMS (frames within 35 dB of the clip's 95th-percentile frame
level, the pause study's rule), integrated loudness in LUFS (ITU-R BS.1770 via pyloudnorm, K-weighted, gated) and the
noise floor (5th-percentile frame level).

OmniVoice's own level logic (utils / models/omnivoice.py): a prompt with RMS < 0.1 is scaled UP to 0.1 before tokenising
and its RMS is kept as ref_rms; the output is then multiplied by ref_rms / 0.1 when ref_rms < 0.1. So 0.1 RMS (-20 dBFS)
is the threshold this script reports against.

    <venv>/bin/python measure_levels.py
"""
import csv
import statistics as st
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

HERE = Path(__file__).parent
AUDIO = HERE.parent / "pause_study" / "audio" / "longest"


def read(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def frame_db(x, sr, win=0.02, hop=0.01):
    w, h = int(win * sr), int(hop * sr)
    n = max(1, 1 + (len(x) - w) // h)
    idx = np.minimum(np.arange(w)[None, :] + h * np.arange(n)[:, None], len(x) - 1)
    return 10 * np.log10(np.maximum(np.mean(x[idx] ** 2, axis=1), 1e-12))


def db(v):
    return 20 * np.log10(max(float(v), 1e-9))


def levels(path):
    x, sr = read(path)
    fd = frame_db(x, sr)
    speech = fd > np.percentile(fd, 95) - 35
    act = float(np.sqrt(np.mean(x[: len(x)] ** 2))) if speech.all() else None
    h = int(0.01 * sr)
    mask = np.repeat(speech, h)[: len(x)]
    if len(mask) < len(x):
        mask = np.concatenate([mask, np.zeros(len(x) - len(mask), dtype=bool)])
    act = float(np.sqrt(np.mean(x[mask] ** 2))) if mask.any() else float("nan")
    meter = pyln.Meter(sr)
    return dict(sr=sr, dur_s=len(x) / sr, peak_dbfs=db(np.max(np.abs(x))), rms=float(np.sqrt(np.mean(x ** 2))),
                rms_dbfs=db(np.sqrt(np.mean(x ** 2))), active_rms_dbfs=db(act), lufs=float(meter.integrated_loudness(x)),
                floor_dbfs=float(np.percentile(fd, 5)))


def main():
    enr, outs = {}, []
    for d in sorted(AUDIO.glob("*/")):
        for p in d.glob("*__1_enrollment_*.wav"):
            spk = p.name.split("__1_enrollment_")[0]
            if spk not in enr:
                enr[spk] = levels(p)
        for p in d.glob("*__[23]_output_*.wav"):
            spk = p.name.split("__")[0]
            ver = "raw" if "__2_output_raw" in p.name else "norm"
            outs.append(dict(speaker=spk, folder=d.name, version=ver, **levels(p)))

    for name, rows, keys in (("levels_enrollments.csv", [dict(speaker=s, **v) for s, v in enr.items()], None),
                             ("levels_outputs.csv", outs, None)):
        with open(HERE / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])

    E = list(enr.values())
    pct = lambda a, p: float(np.percentile(a, p))
    print(f"{len(enr)} enrollments, {len(outs)} outputs")
    for k, lab in (("lufs", "integrated loudness LUFS"), ("rms_dbfs", "RMS dBFS"), ("active_rms_dbfs", "active-speech RMS dBFS"),
                   ("peak_dbfs", "peak dBFS"), ("floor_dbfs", "noise floor dBFS")):
        a = [e[k] for e in E]
        print(f"enrollments {lab:26}: min {min(a):6.1f}  p25 {pct(a,25):6.1f}  median {st.median(a):6.1f}  p75 {pct(a,75):6.1f}  "
              f"max {max(a):6.1f}   range {max(a)-min(a):4.1f} dB")
    below = [s for s, e in enr.items() if e["rms"] < 0.1]
    print(f"enrollments with RMS < 0.1 (-20 dBFS; OmniVoice boosts them and scales the output back down): {len(below)} of {len(enr)}")
    print(f"enrollments with peak < -6 dBFS: {sum(e['peak_dbfs'] < -6 for e in E)};  peak > -1 dBFS: {sum(e['peak_dbfs'] > -1 for e in E)}")

    spk_ref = {}
    for o in outs:
        spk_ref.setdefault(o["speaker"], []).append(o)
    xs = np.array([enr[s]["lufs"] for s in spk_ref]); ys = np.array([st.median(o["lufs"] for o in v) for v in spk_ref.values()])
    xr = np.array([enr[s]["rms_dbfs"] for s in spk_ref]); yr = np.array([st.median(o["rms_dbfs"] for o in v) for v in spk_ref.values()])
    print(f"\noutputs (median per enrollee, n={len(xs)}):")
    a = [o["lufs"] for o in outs]
    print(f"  output LUFS: min {min(a):.1f}  median {st.median(a):.1f}  max {max(a):.1f}  range {max(a)-min(a):.1f} dB;  "
          f"std of enrollee medians {np.std(ys):.2f} dB")
    print(f"  corr(enrollment LUFS, output LUFS) = {np.corrcoef(xs, ys)[0,1]:.2f};  corr(enrollment RMS dBFS, output RMS dBFS) = {np.corrcoef(xr, yr)[0,1]:.2f}")
    slope = np.polyfit(xr, yr, 1)[0]
    print(f"  slope of output RMS dB on enrollment RMS dB: {slope:.2f}")
    within = [np.std([o["lufs"] for o in v]) for v in spk_ref.values() if len(v) > 3]
    print(f"  within one enrollee, across sentences: LUFS std median {st.median(within):.2f} dB")
    lo = [s for s in spk_ref if enr[s]["rms"] < 0.1]; hi = [s for s in spk_ref if enr[s]["rms"] >= 0.1]
    m = lambda g: st.median(st.median(o["lufs"] for o in spk_ref[s]) for s in g) if g else float("nan")
    print(f"  median output LUFS: enrollments with RMS < 0.1 ({len(lo)}): {m(lo):.1f};  RMS >= 0.1 ({len(hi)}): {m(hi):.1f}")
    print("\nper enrollee (enrollment LUFS / RMS dBFS / peak / floor  ->  output median LUFS / RMS dBFS):")
    for s in sorted(spk_ref, key=lambda s: enr[s]["lufs"]):
        e = enr[s]
        print(f"  {s:18} {e['lufs']:6.1f} {e['rms_dbfs']:6.1f} {e['peak_dbfs']:6.1f} {e['floor_dbfs']:7.1f}   ->   "
              f"{st.median(o['lufs'] for o in spk_ref[s]):6.1f} {st.median(o['rms_dbfs'] for o in spk_ref[s]):6.1f}"
              f"{'   (boosted by OmniVoice)' if e['rms'] < 0.1 else ''}")


if __name__ == "__main__":
    main()
