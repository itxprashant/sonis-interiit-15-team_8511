"""The mechanics of the grid path, from a pulled run (sixth stage, step 1: README).

    python -m eval.experiments.prosody_research.grid_check outputs/prosody_research/runs/<run>/out

Run ``measure`` first (it writes ``measures/boundaries.csv``). Printed and written to ``measures/grid_check.md``:

  the loop     the job's own check that an empty grid gives the package's tokens (``bind.json``)
  silence      what the codec writes for digital silence, and what the model itself writes in the frames it leaves
               silent (from the kept grids, ``tok/``, against the waveform before post-processing, ``raw/``)
  held         every held silence: how quiet it decoded and the silence measured at its mark by forced alignment;
               and the phrases a clip leaves silent (at least four fifths of their frames)
  placement    where each held silence falls among the words: on its mark, or with words of the next phrase before
               it (the phrase before ran short of words) or words of its own phrase after it, and whether it then
               sits inside a fact
  arms         per voice and arm: the silence at the plan's marks, unmarked pauses, speaking rate, generation time

CPU only. Read for mechanics; nothing here is a rule about a remedy.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import soundfile as sf

from eval.experiments.prosody_research import acoustics as A
from eval.experiments.prosody_research import infill as G
from eval.experiments.prosody_research import summary as S
from eval.experiments.prosody_research.measure import (
    LOW_CONFIDENCE,
    Run,
    join_boundaries,
)

RUN_FRAMES = 3                  # a frame counts as the model's own silence when it sits inside this many silent frames
UNSPOKEN = 0.8                  # a phrase counts as left silent when this share of its frames is silent
silent_frames = G.silent_frames


def inner(quiet: np.ndarray, run: int = RUN_FRAMES) -> np.ndarray:
    """Frames whose neighbours on both sides are silent too: the inside of a silence, not its edge."""
    out = quiet.copy()
    for k in range(1, run // 2 + 1):
        out[k:] &= quiet[:-k]
        out[:-k] &= quiet[k:]
        out[:k] = False
        out[-k:] = False
    return out


def token_rows(run: Run) -> list[dict]:
    """Per kept grid: the frames the clip leaves silent and what tokens stand there."""
    hop = int(run.bind["generator"]["hop_length"])
    codec = {tuple(c["tokens"]) for c in ((run.bind.get("grid") or {}).get("silence") or {}).get("columns", [])}
    own_path = run.out / "own_pause.json"
    own = {k: {tuple(c) for c in v["columns"]} for k, v in json.loads(own_path.read_text(encoding="utf-8")).items()} if own_path.exists() else {}
    rows = []
    for rid, tts in sorted(run.tts.items()):
        tok, raw = run.out / "tok" / f"{rid}.npy", run.out / "raw" / f"{rid}.flac"
        if not tok.exists() or not raw.exists():
            continue
        tokens = np.load(tok)
        wave, rate = sf.read(raw, dtype="float32")
        quiet = inner(silent_frames(wave, rate, hop)[:tokens.shape[1]])
        held = np.zeros(tokens.shape[1], dtype=bool)
        for h in ((tts.get("grid") or {}).get("holds") or []) if (tts.get("grid") or {}).get("mode") != "plain" else []:
            if h is not None:
                held[h[0]:h[1]] = True
        free = quiet & ~held                                            # silent frames the model wrote itself
        columns = [tuple(int(x) for x in tokens[:, t]) for t in np.flatnonzero(free)]
        req = run.requests[rid]
        regions = (tts.get("grid") or {}).get("regions") or []
        every = silent_frames(wave, rate, hop)[:tokens.shape[1]]
        unspoken = [k for k, (a, b) in enumerate(regions) if b > a and every[a:b].mean() >= UNSPOKEN]
        mine = own.get(tts.get("prompt") or req["voice"], set())
        rows.append({"id": rid, "arm": req["arm"], "voice": req["voice"], "kind": req["kind"], "frames": int(tokens.shape[1]), "own_silent": len(columns),
                         "as_codec": sum(c in codec for c in columns), "as_own": sum(c in mine for c in columns), "columns": columns,
                         "first_layer_as_codec": sum(c[0] in {x[0] for x in codec} for c in columns), "phrases": len(regions), "unspoken": unspoken})
    return rows


def own_pauses(run: Run) -> str:
    """What each voice's own pause was taken from (``own_pause.json``)."""
    path = run.out / "own_pause.json"
    if not path.exists():
        return ""
    made = json.loads(path.read_text(encoding="utf-8"))
    return "The model's own pause, per prompt: " + "; ".join(
        f"`{k}`: {v['frames'][1] - v['frames'][0]} frames of `{v['id']}` ({'inside its speech' if v['inside'] else 'at its end'}"
        f"{'' if v.get('trimmed', True) else ', edges kept: no longer silence in this voice'}, "
        f"{len({tuple(c) for c in v['columns']})} different frames)" for k, v in sorted(made.items())) + "."


def hold_rows(run: Run, bounds: list[dict]) -> list[dict]:
    """One row per held silence: how it decoded and what the aligner measures at its mark."""
    at = {(b["id"], int(b["index"])): b for b in bounds}
    rows = []
    for rid, tts in sorted(run.tts.items()):
        g = tts.get("grid") or {}
        if g.get("mode") not in ("hold", "left"):
            continue
        req = run.requests[rid]
        joins = join_boundaries(run.cases[req["case"]]["words"], tts["pieces"])
        for k, (hold, level) in enumerate(zip(g["holds"], g["held"]["holds"])):
            if hold is None:
                continue
            b = at.get((rid, joins[k])) if k < len(joins) else None
            rows.append({"id": rid, "arm": req["arm"], "voice": req["voice"], "case": req["case"], "hold": k, "frames": hold[1] - hold[0],
                             "held_s": round((hold[1] - hold[0]) / 25.0, 2), "under_speech_db": level["under_speech_db"], "silent": level["silent"],
                             "gap": None if b is None else b["gap"], "pause": None if b is None else b["pause"], "sure": None if b is None else b["sure"]})
    return rows


SEGMENT_GAP_S = 0.100           # speech on either side of a silence this long is two segments
EDGE_S = 0.250                  # the first and the last stretch of sound may differ this much in length across the post-processing


def speech_segments(wave: np.ndarray, rate: int) -> list[tuple[float, float]]:
    """[(start, end)] seconds of every stretch of sound between silences of ``SEGMENT_GAP_S`` or more."""
    total, at, out = np.asarray(wave).size / rate, 0.0, []
    for a, b in A.silences(wave, rate, min_s=SEGMENT_GAP_S):
        if a > at:
            out.append((at, a))
        at = b
    if total > at:
        out.append((at, total))
    return out


def time_map(raw: np.ndarray, final: np.ndarray, rate: int, tolerance: float = 0.05, back: bool = False):
    """Seconds of the waveform before post-processing -> seconds of the returned clip (``back``: the other way), or
    None when the two cannot be matched. The generator's post-processing only removes silence (the ends, and the middle of a silence longer than a
    second), fades the two ends and pads, so the stretches of sound are the same in both and in the same order. They
    are matched in order; a faint stretch at an end of the first waveform may be missing from the second, and the
    first and last matched stretch may differ in length (the fades). A time inside a silence maps into that silence."""
    a, b = speech_segments(raw, rate), speech_segments(final, rate)
    best = None
    for skip in range(len(a) - len(b) + 1):
        part = a[skip:skip + len(b)]
        miss = [abs((x[1] - x[0]) - (y[1] - y[0])) for x, y in zip(part, b)]
        ends = [miss[0], miss[-1]] if miss else []
        if b and max(miss[1:-1] or [0.0]) <= tolerance and max(ends) <= EDGE_S and (best is None or sum(miss) < best[0]):
            best = (sum(miss), part)
    if best is None:
        return None
    a = best[1]
    shift = [b[k][1] - a[k][1] if k == 0 else b[k][0] - a[k][0] for k in range(len(a))]     # the first stretch by its end, the rest by their start
    total = np.asarray(final).size / rate

    def to_final(t: float) -> float:
        for k in range(len(a)):
            if t <= a[k][1]:
                return min(max(t + shift[k], b[k - 1][1] if k else 0.0), b[k][1])
        return min(t + shift[-1], total)

    def to_raw(t: float) -> float:
        for k in range(len(b)):
            if t <= b[k][1]:
                return min(max(t - shift[k], a[k - 1][1] if k else 0.0), a[k][1])
        return min(t - shift[-1], np.asarray(raw).size / rate)
    return to_raw if back else to_final


def placement_rows(run: Run, variant: str = "dual") -> list[dict]:
    """One row per held silence of a fully aligned clip: the words that are on the wrong side of it. The hold is
    placed in the returned clip through ``time_map``; a word is placed by its middle and counted when confidently
    aligned."""
    rate = float(run.bind["generator"]["frame_rate"])
    rows = []
    for rid, tts in sorted(run.tts.items()):
        g = tts.get("grid") or {}
        if g.get("mode") not in ("hold", "left") or rid not in run.align:
            continue
        req, al = run.requests[rid], run.align[rid]
        case = run.cases[req["case"]]
        times, conf = al[variant]["times"], al[variant]["confidence"]
        if any(t is None for t in times):
            continue
        raw, sr = sf.read(run.out / "raw" / f"{rid}.flac", dtype="float32")
        final, sr2 = sf.read(run.out / "wav" / f"{rid}.wav", dtype="float32")
        to_final = time_map(raw, final, sr) if sr == sr2 else None
        if to_final is None:
            continue
        mid = [(t[0] + t[1]) / 2 for t in times]
        sure = [c is not None and c >= LOW_CONFIDENCE for c in conf]
        ends = join_boundaries(case["words"], tts["pieces"])
        for k, hold in enumerate(g["holds"]):
            if hold is None or k >= len(ends):
                continue
            a, b = to_final(hold[0] / rate), to_final(hold[1] / rate)
            early = sum(1 for i in range(ends[k] + 1, len(mid)) if sure[i] and mid[i] < a)        # the next phrases' words before the hold
            late = sum(1 for i in range(ends[k] + 1) if sure[i] and mid[i] > b)                   # this phrase's words after it
            left = max((i for i in range(len(mid)) if mid[i] <= a), default=None)
            right = min((i for i in range(len(mid)) if mid[i] >= b), default=None)
            inside = left is not None and right is not None and case["group"][left] is not None and case["group"][left] == case["group"][right]
            rows.append({"id": rid, "arm": req["arm"], "voice": req["voice"], "case": req["case"], "kind": case["kind"], "hold": k, "early": early, "late": late,
                             "on_mark": early == 0 and late == 0, "inside_fact": bool(inside),
                             "between": (case["words"][left] if left is not None else "", case["words"][right] if right is not None else "")})
    return rows


def placement_table(rows: list[dict]) -> list[str]:
    lines = [("| voice | arm | held silences in aligned clips | on their mark | words of the next phrase come first | words of their own phrase come after | "
             "inside a fact | words on the wrong side, per hold |"), "|---|---|---:|---:|---:|---:|---:|---:|"]
    for voice in sorted({r["voice"] for r in rows}):
        for arm in sorted({r["arm"] for r in rows if r["voice"] == voice}):
            rs = [r for r in rows if r["voice"] == voice and r["arm"] == arm]
            lines.append(f"| {voice} | {arm} | {len(rs)} | {S.cell(sum(r['on_mark'] for r in rs), len(rs))} | {sum(r['early'] > 0 for r in rs)} | "
                         f"{sum(r['late'] > 0 for r in rs)} | {sum(r['inside_fact'] for r in rs)} | {statistics.fmean(r['early'] + r['late'] for r in rs):.2f} |")
    return lines


def report(out: Path) -> str:
    run = Run(out)
    clips, asr, bounds, bind = S.load(out)
    g = bind.get("grid") or {}
    lines = [f"# {bind.get('design')} ({bind.get('job_id')}): the grid path", "", "## The loop", ""]
    for row in g.get("parity", []):
        lines.append(f"- `{row['id']}`, {row['frames']} frames: an empty grid gives the package's tokens: **{row['fill_equals_package']}**; "
                     f"a repeat gives them again: **{row['repeat_equals']}**")
    sil = g.get("silence") or {}
    lines += ["", "## Silence in tokens", "",
              (f"The codec's {sil.get('frames')} frames of digital silence: {sil.get('distinct')} different frames, the commonest in "
              f"{sil.get('commonest_share')} of them (`{sil.get('commonest')}`); decoded they peak at {sil.get('decoded_peak_db')} dBFS "
              f"(RMS {sil.get('decoded_rms_db')} dBFS)."), "",
              ("| voice | arm | clips with a kept grid | silent frames the model wrote, per clip | of them a frame of the codec's silence | "
              "its first layer alone | a frame of the voice's own pause | phrases left silent |"),
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    toks = token_rows(run)
    for voice in sorted({r["voice"] for r in toks}):
        for arm in sorted({r["arm"] for r in toks if r["voice"] == voice}):
            rs = [r for r in toks if r["voice"] == voice and r["arm"] == arm]
            n = sum(r["own_silent"] for r in rs)
            lines.append(f"| {voice} | {arm} | {len(rs)} | {n / len(rs):.1f} | {S.cell(sum(r['as_codec'] for r in rs), n)} | "
                         f"{S.cell(sum(r['first_layer_as_codec'] for r in rs), n)} | {S.cell(sum(r['as_own'] for r in rs), n)} | "
                         f"{S.cell(sum(len(r['unspoken']) for r in rs), sum(r['phrases'] for r in rs))} |")
    if own_note := own_pauses(run):
        lines += ["", own_note]
    holds = hold_rows(run, bounds)
    lines += ["", "## Held silences", "",
              ("| voice | arm | held silences | decoded silent (35 dB under speech) | level under speech, median (dB) | aligned on both sides | "
              "of them a silence of 150 ms or more at the mark | silence at the mark, median (ms) | least (ms) |"), "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for voice in sorted({r["voice"] for r in holds}):
        for arm in sorted({r["arm"] for r in holds if r["voice"] == voice}):
            rs = [r for r in holds if r["voice"] == voice and r["arm"] == arm]
            sure = [r for r in rs if r["sure"]]
            gaps = sorted(r["gap"] for r in sure)
            lines.append(f"| {voice} | {arm} | {len(rs)} | {S.cell(sum(r['silent'] for r in rs), len(rs))} | "
                         f"{statistics.median(r['under_speech_db'] for r in rs):.1f} | {len(sure)} | {S.cell(sum(r['pause'] for r in sure), len(sure))} | "
                         f"{round(1000 * statistics.median(gaps)) if gaps else '–'} | {round(1000 * gaps[0]) if gaps else '–'} |")
    bad = [r for r in holds if not r["silent"] or (r["sure"] and not r["pause"])]
    total = len(holds)
    lines += ["", f"Held silences that did not decode silent, or with words across them: {len(bad)} of {total}"
              + (": " + "; ".join(f"`{r['id']}` hold {r['hold']} ({r['under_speech_db']} dB, gap {r['gap']})" for r in bad) if bad else "."), "",
              "## Where the held silences fall", ""] + placement_table(placed := placement_rows(run)) + [
              "", "Held silences inside a fact: " + ("; ".join(f"`{r['id']}` hold {r['hold']} (between `{r['between'][0]}` and `{r['between'][1]}`)"
                                                               for r in placed if r["inside_fact"]) or "none") + ".", "",
              "## Arms", "",
              ("| voice | arm | clips | seconds | syllables/s between pauses | marks with a pause | silence at a mark, median (ms) | unmarked pauses per reply | "
              "pauses inside a fact | facts heard | codes exact, names split | generation (s) | first audio (s) |"),
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    kinds = ("fact", "control", "medium")
    for voice in sorted({c["voice"] for c in clips}):
        for arm in sorted({c["arm"] for c in clips if c["voice"] == voice}):
            r = S.arm_row(clips, asr, bounds, voice, arm, kinds)
            if not r:
                continue
            lines.append(f"| {voice} | {arm} | {r['n']} | {r['seconds']:.1f} | {r['articulation']:.2f} | {S.cell(*r['marked'])} | {r['marked_gap_ms']} | "
                         f"{r['unmarked'][0] / r['n']:.2f} | {r['inside'][0]}/{r['inside'][1]} | {S.cell(*r['facts']) if r['facts'] else '–'} | "
                         f"{S.cell(*r['codes_split']) if r['codes_split'] else '–'} | {r['latency']:.2f} | {r['first']:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    text = report(a.out)
    (a.out / "measures" / "grid_check.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
