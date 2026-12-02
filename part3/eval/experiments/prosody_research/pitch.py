"""Does a reply spoken phrase by phrase end every phrase like a sentence? Pitch before a comma, arm against arm.

    python -m eval.experiments.prosody_research.pitch outputs/prosody_research/runs/<run>/out --arms A Pj --voice member_k_pvcmix_ta

A phrase plan generates each phrase as an utterance of its own. The risk it brings is intonation: a falling, finished
pitch before every comma instead of the level or rising one a speaker uses when more is coming. This measures, at
every comma-class mark that the phrase plan cuts at and in the same places of the other arm:

  before   pitch of the last voiced 250 ms before the mark, in semitones against the clip's median
  reset    pitch of the first voiced 250 ms after the mark minus ``before``
  step     speech level of the 500 ms after the mark minus the 500 ms before it (dB), and its size: a join between two
           separately generated phrases could make the voice jump in loudness
and the same ``before`` at the end of the reply (a real sentence end) as the reference for "finished".

Pitch is tracked here with a plain autocorrelation tracker (numpy; no model). It is checked against the pyin tracks
the GPU job stored for the question and statement replies before any arm is compared (``check``): the share of frames
both call voiced whose pitch agrees within one semitone. A pitch track is not a listener.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import soundfile as sf

from eval.experiments.prosody_research.measure import LOW_CONFIDENCE, Run, bootstrap

HOP_S, FRAME_S, FMIN, FMAX, VOICED = 0.010, 0.040, 60.0, 400.0, 0.45
WINDOW_S, MIN_FRAMES = 0.250, 6


def track(wave: np.ndarray, rate: int) -> np.ndarray:
    """F0 in Hz every 10 ms (NaN where unvoiced): the shortest period between 60 and 400 Hz whose normalised
    autocorrelation peak in a 40 ms frame is within a tenth of the best one, kept when the best reaches ``VOICED``; a
    five-frame median removes single octave jumps."""
    wave = np.asarray(wave, dtype=np.float64).reshape(-1)
    n, hop = int(FRAME_S * rate), int(HOP_S * rate)
    lo, hi = int(rate / FMAX), int(rate / FMIN)
    window = np.hanning(n)
    out = []
    for start in range(0, max(wave.size - n, 0) + 1, hop):
        frame = wave[start:start + n]
        frame = (frame - frame.mean()) * window
        energy = float(frame @ frame)
        if energy < 1e-8:
            out.append(np.nan)
            continue
        spec = np.fft.rfft(frame, 2 * n)
        ac = np.fft.irfft(spec * np.conj(spec))[:hi + 1]
        norm = np.fft.irfft(np.abs(np.fft.rfft(window, 2 * n)) ** 2)[:hi + 1]
        ac = ac / np.maximum(norm, 1e-12) / (ac[0] / norm[0])            # the window's own taper taken out
        best = float(ac[lo:hi + 1].max())
        if best < VOICED:
            out.append(np.nan)
            continue
        part = ac[lo:hi + 1]                                              # the shortest period that is nearly as good as the best:
        peaks = [i for i in range(1, part.size - 1) if part[i] >= part[i - 1] and part[i] >= part[i + 1] and part[i] >= 0.9 * best]
        k = lo + (peaks[0] if peaks else int(np.argmax(part)))            # a tone repeats at every multiple of its period
        if 0 < k < hi:                                                    # parabolic refinement of the peak
            a, b, c = ac[k - 1], ac[k], ac[k + 1]
            k = k + 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c != 0 else k
        out.append(rate / k)
    f0 = np.array(out, dtype=float)
    smooth = f0.copy()
    for i in range(f0.size):
        near = f0[max(0, i - 2):i + 3]
        near = near[np.isfinite(near)]
        if np.isfinite(f0[i]) and near.size >= 3:
            smooth[i] = float(np.median(near))
    return smooth


def semitones(f0: np.ndarray) -> np.ndarray:
    voiced = f0[np.isfinite(f0)]
    return 12 * np.log2(f0 / np.median(voiced)) if voiced.size else f0


def level(st: np.ndarray, a: float, b: float) -> float | None:
    """Median pitch (semitones) of the voiced frames between seconds ``a`` and ``b``; None with fewer than six."""
    part = st[max(0, int(a / HOP_S)):max(0, int(b / HOP_S))]
    part = part[np.isfinite(part)]
    return float(np.median(part)) if part.size >= MIN_FRAMES else None


def loudness(wave: np.ndarray, rate: int, a: float, b: float) -> float | None:
    """Speech level (dB) between seconds ``a`` and ``b``: RMS of the 20 ms frames within 20 dB of the loudest one there."""
    part = np.asarray(wave, dtype=np.float64).reshape(-1)[max(0, int(a * rate)):max(0, int(b * rate))]
    n = int(0.020 * rate)
    if part.size < 5 * n:
        return None
    frames = part[:part.size // n * n].reshape(-1, n)
    power = (frames ** 2).mean(axis=1)
    loud = power[power >= power.max() * 10 ** (-20 / 10)]
    return float(10 * np.log10(max(loud.mean(), 1e-12))) if loud.size >= 3 else None


def check(run: Run, voice: str, limit: int = 60) -> dict:
    """Agreement with the stored pyin tracks on clips that have one: voiced frames in both, within one semitone."""
    both = close = clips = 0
    for rid, row in sorted(run.f0.items()):
        req = run.requests.get(rid)
        path = run.out / "wav" / f"{rid}.wav"
        if not req or req["voice"] != voice or not path.exists():
            continue
        wave, rate = sf.read(path, dtype="float32")
        mine = track(wave, rate)
        ref = np.array([np.nan if x is None else x for x in row["f0"]], dtype=float)
        n = min(mine.size, ref.size)
        ok = np.isfinite(mine[:n]) & np.isfinite(ref[:n])
        both += int(ok.sum())
        close += int((np.abs(12 * np.log2(mine[:n][ok] / ref[:n][ok])) <= 1.0).sum())
        clips += 1
        if clips >= limit:
            break
    return {"clips": clips, "frames": both, "within_one_semitone": round(close / both, 4) if both else None}


def rows(run: Run, voice: str, arms, variant: str = "dual", cut_arm: str | None = None) -> list[dict]:
    """One row per (reply clip, comma-class mark the phrase plan cuts at) and one per reply end."""
    plan_arm = cut_arm or arms[-1]
    out = []
    for rid, req in sorted(run.requests.items()):
        if req["kind"] != "reply" or req["voice"] != voice or req["arm"] not in arms:
            continue
        case = run.cases[req["case"]]
        src = run.source(rid)
        if case["kind"] not in ("fact", "control") or src not in run.align or not (run.out / "wav" / f"{src}.wav").exists():
            continue
        planned = run.requests.get(f"{req['case']}.{plan_arm}.{voice}.r{req['rep']}")
        segs = (planned or {}).get("segments") or []
        cuts = {s["words"][1] for s in segs[:-1] if s["end_mark"] == "minor"}
        if not cuts:
            continue
        al = run.align[src][variant]
        times, conf = al["times"], al["confidence"]
        if any(t is None for t in times):
            continue
        wave, rate = sf.read(run.out / "wav" / f"{src}.wav", dtype="float32")
        st = semitones(track(wave, rate))
        end = level(st, times[-1][1] - WINDOW_S, times[-1][1] + 0.05)
        for i in sorted(cuts):
            if min(conf[i], conf[i + 1]) < LOW_CONFIDENCE:
                continue
            before, after = level(st, times[i][1] - WINDOW_S, times[i][1] + 0.02), level(st, times[i + 1][0] - 0.02, times[i + 1][0] + WINDOW_S)
            if before is None:
                continue
            la, lb = loudness(wave, rate, times[i][1] - 0.5, times[i][1]), loudness(wave, rate, times[i + 1][0], times[i + 1][0] + 0.5)
            step = None if la is None or lb is None else round(lb - la, 2)
            out.append({"case": req["case"], "arm": req["arm"], "rep": req["rep"], "boundary": i, "before": round(before, 2),
                            "reset": None if after is None else round(after - before, 2), "reply_end": None if end is None else round(end, 2),
                            "step": step, "step_size": None if step is None else abs(step)})
    return out


def compare(found, a, b) -> dict:
    """Paired by reply, mark and repeat, averaged within a reply: ``b`` minus ``a``, with an interval over replies."""
    key = lambda r: (r["case"], r["boundary"], r["rep"])
    left, right = {key(r): r for r in found if r["arm"] == a}, {key(r): r for r in found if r["arm"] == b}
    out = {}
    for field in ("before", "reset", "step", "step_size"):
        per = {}
        for k in set(left) & set(right):
            if left[k].get(field) is not None and right[k].get(field) is not None:
                per.setdefault(k[0], []).append(right[k][field] - left[k][field])
        out[field] = dict(bootstrap([statistics.fmean(v) for _, v in sorted(per.items())], f"pitch|{a}|{b}|{field}"), marks=sum(map(len, per.values())))
    return out


def table(found, arms) -> str:
    lines = [("| arm | marks | pitch before a comma (st against the clip median) | at the end of the reply | rise after the comma (st) | "
             "level step across the comma (dB) | its size (dB) |"), "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        rs = [r for r in found if r["arm"] == arm]
        if not rs:
            continue

        def mean(k, rs=rs):
            vals = [r[k] for r in rs if r.get(k) is not None]
            return statistics.fmean(vals) if vals else float("nan")
        lines.append(f"| {arm} | {len(rs)} | {mean('before'):+.2f} | {mean('reply_end'):+.2f} | {mean('reset'):+.2f} | {mean('step'):+.2f} | "
                     f"{mean('step_size'):.2f} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--arms", nargs="+", default=["A", "Pj"], help="the last one is the phrase plan whose cuts are measured")
    p.add_argument("--voice", required=True)
    a = p.parse_args()
    run = Run(a.out)
    agreement = check(run, a.voice)
    found = rows(run, a.voice, a.arms)
    result = {"voice": a.voice, "arms": a.arms, "tracker_against_pyin": agreement, "rows": len(found),
                  "contrasts": {f"{b} - {a.arms[0]}": compare(found, a.arms[0], b) for b in a.arms[1:]}}
    (a.out / "measures").mkdir(exist_ok=True)
    (a.out / "measures" / f"pitch_{a.voice}.json").write_text(json.dumps(dict(result, table=found), ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                                                             encoding="utf-8")
    print(json.dumps(result, indent=1))
    print(table(found, a.arms))


if __name__ == "__main__":
    main()
