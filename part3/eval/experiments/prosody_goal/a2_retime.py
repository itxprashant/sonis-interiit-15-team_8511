"""A2 (research-only under D3): the retimer, applied to stored clips of the current handoff, measured on CPU.

    python -m eval.experiments.prosody_goal.a2_retime <run out> [--arm A] [--ref HtW331] [--out a2.md]

README A2: inside the reply every silence of >= 150 ms at an unmarked boundary (spelled-code / protected groups excepted)
is cut to 70 ms with a 10 ms crossfade; the silence at a mark is set to the plan's 0.30 s (minor) / 0.50 s (major): cut
when longer, room tone (the clip's own, never zeros) inserted when shorter. Edits run right to left so earlier times hold.
After editing, gaps are re-measured with the study's silence detector on the edited audio and the word times shifted by
the edits (no re-alignment). Reported per voice, paired per reply against the reference arm (HtW331, the same replies):
unplanned pauses per reply (rule: upper bound <= 0), and the click check (spectral flux in a 20 ms window at every edit
under the clip's own 99th percentile frame flux). Facts heard after editing need the recogniser (GPU): **not run**.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from eval.experiments.prosody_goal import bench_ops as O
from eval.experiments.prosody_research import acoustics as A
from eval.experiments.prosody_research.measure import bootstrap

UNMARKED_CUT = ("switch", "plain", "group_edge", "glued")       # never "inside_group" (codes / facts keep their pauses)
MARK_SECONDS = {"minor": 0.30, "major": 0.50}
RESIDUAL_S, XFADE_S = 0.070, 0.010


def cut(wav, sr, s0, s1, keep_s):
    """Shorten the silence [s0, s1] to keep_s (half each side), 10 ms raised-cosine crossfade at the join."""
    s, e = int(round(s0 * sr)), int(round(s1 * sr))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    half, xf = int(round(keep_s / 2 * sr)), int(round(XFADE_S * sr))  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    a_end, b_start = s + half, e - half
    if b_start - a_end <= xf:
        return wav, 0.0
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, xf))
    joined = wav[a_end - xf:a_end] * (1 - ramp) + wav[b_start:b_start + xf] * ramp
    out = np.concatenate([wav[:a_end - xf], joined, wav[b_start + xf:]])
    return out.astype(np.float32), (wav.size - out.size) / sr


def flux(wav, sr):
    hop, win = int(0.010 * sr), int(0.020 * sr)
    frames = np.lib.stride_tricks.sliding_window_view(wav, win)[::hop]
    mag = np.abs(np.fft.rfft(frames * np.hanning(win), axis=1))
    f = np.r_[0.0, np.sqrt(((np.diff(mag, axis=0).clip(min=0)) ** 2).sum(axis=1))]
    return f, hop


def retime(wav, sr, times, bounds, sil):
    """times: word (start, end); bounds: index -> class; sil: silences. -> (edited wav, new times, edit points (s))."""
    times = [list(t) for t in times]
    words = [{"start": t[0], "end": t[1]} for t in times]
    tone = O.room_tone(wav, sr, words)
    edits = []
    for i in sorted(bounds, reverse=True):
        cls = bounds[i]
        lo, hi = times[i][1], times[i + 1][0]
        parts = [(max(s, lo - 0.04), min(e, hi + 0.04)) for s, e in sil if min(e, hi + 0.04) > max(s, lo - 0.04)]
        total = sum(e - s for s, e in parts)
        if cls in UNMARKED_CUT and total >= A.PAUSE_S:
            target = RESIDUAL_S
        elif cls in MARK_SECONDS:
            target = MARK_SECONDS[cls]
        else:
            continue
        if parts and total > target + 0.02:
            s0, s1 = max(parts, key=lambda p: p[1] - p[0])
            keep = max(0.0, (s1 - s0) - (total - target))
            wav, removed = cut(wav, sr, s0, s1, keep)
            shift, at = -removed, s0
        elif total < target - 0.02:
            at = (lo + hi) / 2 if hi > lo else hi
            wav, _ = O.insert_pause(wav, sr, at, (target - total) * 1000, tone)
            shift = target - total
        else:
            continue
        edits.append(at)
        for k in range(i + 1, len(times)):
            times[k] = [times[k][0] + shift, times[k][1] + shift]
    return wav, times, edits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--arm", default="A")
    ap.add_argument("--ref", default="HtW331")
    ap.add_argument("--out", dest="md", type=Path)
    a = ap.parse_args()
    out = a.out
    bnd = defaultdict(dict)
    unplanned_ref = defaultdict(lambda: defaultdict(float))
    for r in csv.DictReader(open(out / "measures" / "boundaries.csv", encoding="utf-8")):  # noqa: SIM115 - handle lifetime kept as written
        if r["duplicate"] == "True" or r["sure"] != "True":
            continue
        if r["arm"] == a.arm:
            bnd[r["id"]][int(r["index"])] = r["cls"]
        if r["arm"] == a.ref and r["cls"] in ("switch", "plain", "group_edge", "glued", "inside_group") and r["pause"] == "True":
            unplanned_ref[r["voice"]][(r["case"], r["rep"])] += 1
    align = {}
    for line in open(out / "align.jsonl", encoding="utf-8"):  # noqa: SIM115 - handle lifetime kept as written
        row = json.loads(line)
        align[row["id"]] = row
    req = {}
    for line in open(out / "requests.jsonl", encoding="utf-8"):  # noqa: SIM115 - handle lifetime kept as written
        r = json.loads(line)
        req[r["id"]] = r
    per_voice = defaultdict(dict)
    clicks = defaultdict(lambda: [0, 0])
    for cid, bounds in sorted(bnd.items()):
        r, al = req.get(cid), align.get(cid)
        if not r or not al or r["voice"].startswith("member_k") or not al["dual"].get("times"):
            continue
        times = [tuple(t) if t else None for t in al["dual"]["times"]]
        if any(t is None for t in times):
            continue
        wav, sr = sf.read(out / "wav" / f"{cid}.wav", dtype="float32")
        try:
            new, nt, edits = retime(wav, sr, times, bounds, [tuple(s) for s in al["silences"]])
        except Exception:  # noqa: BLE001, S112 - a failure is handled or skipped as before
            continue
        sil = A.silences(new, sr)
        gaps = A.boundary_gaps([tuple(t) for t in nt], sil, window="edges")
        n_un = sum(1 for i, c in bounds.items() if c in ("switch", "plain", "group_edge", "glued", "inside_group")
                   and i < len(gaps) and gaps[i] >= A.PAUSE_S)
        per_voice[r["voice"]][(r["case"], str(r["rep"]))] = n_un
        f, hop = flux(new, sr)
        p99 = np.percentile(f, 99)
        for t in edits:
            k = int(t * sr / hop)
            w = f[max(0, k - 2):k + 3]
            clicks[r["voice"]][0] += int(w.size and w.max() >= p99)
            clicks[r["voice"]][1] += 1
    lines = [f"# A2 retimer on stored `{a.arm}` clips of {out.parent.name} against `{a.ref}` (research-only under D3; facts not run)", "",
             "| voice | replies | unplanned / reply: retimed | ref | retimed - ref (95%) | edits at >= p99 flux | rule (upper <= 0) |", "|---|---:|---:|---:|---|---|---|"]
    for voice, d in sorted(per_voice.items()):
        reps = defaultdict(list)
        refs = defaultdict(list)
        for (case, rep), n in d.items():
            reps[case].append(n)
            refs[case].append(unplanned_ref[voice].get((case, rep), 0.0))
        diffs = [float(np.mean(reps[c]) - np.mean(refs[c])) for c in reps]
        b = bootstrap(diffs, f"a2|{voice}") if diffs else None
        lo, hi = (b["lo"], b["hi"]) if isinstance(b, dict) else (b[1], b[2]) if b else (float("nan"), float("nan"))
        m_r = np.mean([np.mean(v) for v in reps.values()])
        m_f = np.mean([np.mean(v) for v in refs.values()])
        c = clicks[voice]
        lines.append(f"| {voice} | {len(reps)} | {m_r:.2f} | {m_f:.2f} | {m_r - m_f:+.2f} [{lo:+.2f}, {hi:+.2f}] | {c[0]} of {c[1]} | "
                     f"{'holds' if hi <= 0 else 'fails'} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.md:
        a.md.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
