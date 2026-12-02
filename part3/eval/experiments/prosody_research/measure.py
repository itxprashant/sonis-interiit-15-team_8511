"""Turn a pulled run into tables: is the aligner admitted, where are the silences, what changes between arms.

    python -m eval.experiments.prosody_research.measure outputs/prosody_research/runs/<run>/out

Reads the job's files (cases.json, requests.jsonl, tts.jsonl, compose.jsonl, align.jsonl, asr.jsonl, f0.jsonl) and
writes ``measures/``: validation.json (aligner admission), clips.csv (one row per clip), boundaries.csv (one row per
clip x word boundary), contrasts.json (paired arm differences with bootstrap intervals), tables.md.

CPU only. Nothing here is a naturalness score: README.md "Not claimed".
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
from frontend.handoff import letters

from eval.experiments.prosody_research import acoustics as A
from shared.rng import rng_for

UNMARKED = ("inside_group", "glued", "group_edge", "switch", "plain")
MARKED = ("minor", "major")                        # a mark the current handoff writes
LOST = ("lost_minor", "lost_major")                # a mark only the source had (an opening bracket, a line break)
CLASSES = UNMARKED + ("inside_group_marked",) + MARKED + LOST
EPS = 1e-6                                         # silences come on a 5 ms grid: "at least 150 ms" includes 150
LOW_CONFIDENCE = 0.05
VARIANTS = (("single", "edges"), ("single", "centres"), ("dual", "edges"), ("dual", "centres"))
CRITERIA = {"edge_median_s": 0.060, "edge_p90_s": 0.150, "attributed": 0.90, "measured_within_s": 0.050, "measured": 0.90, "no_false_pause": 0.90}


def read_jsonl(path):
    path = Path(path)
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def boundary_class(b: dict) -> str:
    """One class per place between two words, from the source: the same in every arm."""
    if b["in_group"]:
        return "inside_group_marked" if b["mark"] != "none" else "inside_group"
    if b["glued"]:
        return "glued"
    if b["source_mark"] in MARKED:
        return b["source_mark"] if b["mark"] != "none" else "lost_" + b["source_mark"]
    if b["group_edge"]:
        return "group_edge"
    return "switch" if b["switch"] else "plain"


def join_boundaries(words: list[str], pieces: list[dict]) -> list[int]:
    """Word-boundary indices where one generated piece ends and the next begins."""
    ends, total = [], 0
    for w in words:
        total += len(letters(w))
        ends.append(total)
    out, at = [], 0
    for piece in pieces[:-1]:
        at += len(letters(piece["text"]))
        if at in ends:
            out.append(ends.index(at))
    return out


class Run:
    def __init__(self, out):
        self.out = Path(out)
        self.cases = json.loads((self.out / "cases.json").read_text(encoding="utf-8"))
        self.requests = {r["id"]: r for r in read_jsonl(self.out / "requests.jsonl")}
        self.tts = {r["id"]: r for r in read_jsonl(self.out / "tts.jsonl")}
        self.align = {r["id"]: r for r in read_jsonl(self.out / "align.jsonl")}
        self.compose = {r["id"]: r for r in read_jsonl(self.out / "compose.jsonl")}
        self.asr = {r["id"]: r for r in read_jsonl(self.out / "asr.jsonl")}
        self.f0 = {r["id"]: r for r in read_jsonl(self.out / "f0.jsonl")}
        self.bind = json.loads((self.out / "bind.json").read_text(encoding="utf-8")) if (self.out / "bind.json").exists() else {}

    def source(self, rid):
        """The clip a request's measurements come from (itself, or the identical request it points at)."""
        return self.requests[rid].get("same_as") or rid

    def redo_silences(self, floor_db: float):
        """Find the silences again from the pulled waveforms at another floor (the job stored them at ``A.FLOOR_DB``)."""
        import soundfile as sf
        for rid, row in self.align.items():
            wave, rate = sf.read(self.out / "wav" / f"{rid}.wav", dtype="float32", always_2d=True)
            row["silences"] = [list(x) for x in A.silences(wave.mean(axis=1), rate, floor_db=floor_db)]


# ------------------------------------------------------------------------------------------------- aligner admission
GAP_MODE = "sum"          # README "Amendment 1": all silent time between two words; "longest" is the measure first declared


def gaps_of(row, variant, window, mode=None):
    times = row[variant]["times"]
    if any(t is None for t in times):
        return None, times
    return A.boundary_gaps([tuple(t) for t in times], [tuple(s) for s in row["silences"]], window=window, mode=mode or GAP_MODE), times


def validation(run: Run) -> dict:
    """Score every aligner variant on the clips with a known cut. Replies alternate between choosing the variant and
    reporting it, so the reported numbers are not the ones the choice was made on."""
    comps = [c for c in run.compose.values() if c["id"] in run.align]
    case_ids = sorted({run.requests[c["id"]]["case"] for c in comps})
    choose = set(case_ids[0::2])
    report = set(case_ids[1::2]) or set(case_ids)               # a single reply (a smoke run) reports on what it chose from
    rows = []
    for c in comps:
        req, row = run.requests[c["id"]], run.align[c["id"]]
        b = c["boundary"]
        for variant, window in VARIANTS:
            gaps, times = gaps_of(row, variant, window, "longest")
            if gaps is None:
                rows.append({"id": c["id"], "case": req["case"], "variant": variant, "window": window, "aligned": False})
                continue
            near = range(max(0, b - 2), min(len(gaps), b + 3))
            rows.append({
                "id": c["id"], "case": req["case"], "voice": req["voice"], "kind": c["boundary_kind"], "gap_s": c["gap_s"], "variant": variant, "window": window,
                "aligned": True,
                "left_error": abs(times[b][1] - c["left_end"]), "right_error": abs(times[b + 1][0] - c["right_start"]),
                "measured": gaps[b], "attributed": max(near, key=lambda k: gaps[k]) == b,
                "confidence": min(row[variant]["confidence"][b], row[variant]["confidence"][b + 1])})

    def score(sel):
        ok = [r for r in sel if r["aligned"]]
        if not ok:
            return {"clips": len(sel), "aligned": 0}
        edges = sorted([r["left_error"] for r in ok] + [r["right_error"] for r in ok])
        placed = [r for r in ok if r["gap_s"] >= A.PAUSE_S]
        zero = [r for r in ok if r["gap_s"] == 0]
        return {
            "clips": len(sel), "aligned": len(ok), "edge_median_s": round(statistics.median(edges), 4),
            "edge_p90_s": round(edges[min(len(edges) - 1, int(math.ceil(0.9 * len(edges))) - 1)], 4),  # noqa: RUF046 - kept as written, the value may be a numpy scalar
            "attributed": round(sum(r["attributed"] for r in placed) / max(len(placed), 1), 4), "inserted": len(placed),
            "measured_within": round(sum(abs(r["measured"] - r["gap_s"]) <= CRITERIA["measured_within_s"] for r in placed) / max(len(placed), 1), 4),
            "no_false_pause": round(sum(r["measured"] < A.PAUSE_S for r in zero) / max(len(zero), 1), 4), "zero_cuts": len(zero)}

    table = {f"{v}/{w}": {"choose": score([r for r in rows if (r["variant"], r["window"]) == (v, w) and r["case"] in choose]),
                              "report": score([r for r in rows if (r["variant"], r["window"]) == (v, w) and r["case"] in report]),
                              "by_kind": {k: score([r for r in rows if (r["variant"], r["window"]) == (v, w) and r.get("kind") == k])
                                       for k in sorted({r.get("kind") for r in rows if r.get("kind")})}}
             for v, w in VARIANTS}
    for (v, w), t in zip(VARIANTS, table.values()):
        mine = [r for r in rows if (r["variant"], r["window"]) == (v, w) and r.get("aligned")]
        t["by_confidence"] = {"low": score([r for r in mine if r["confidence"] < LOW_CONFIDENCE]),
                                  "rest": score([r for r in mine if r["confidence"] >= LOW_CONFIDENCE])}
        t["by_voice"] = {voice: score([r for r in mine if r["voice"] == voice]) for voice in sorted({r["voice"] for r in mine})}
    usable = {k: t for k, t in table.items() if t["choose"].get("aligned")}
    chosen = min(usable, key=lambda k: (usable[k]["choose"]["edge_median_s"], -usable[k]["choose"]["attributed"])) if usable else None
    rep = table[chosen]["report"] if chosen else {}
    checks = {
        "edge_median": rep.get("edge_median_s", 9) <= CRITERIA["edge_median_s"], "edge_p90": rep.get("edge_p90_s", 9) <= CRITERIA["edge_p90_s"],
        "attributed": rep.get("attributed", 0) >= CRITERIA["attributed"], "measured": rep.get("measured_within", 0) >= CRITERIA["measured"],
        "no_false_pause": rep.get("no_false_pause", 0) >= CRITERIA["no_false_pause"]} if rep.get("aligned") else {}
    return {"composites": len(comps), "choose_cases": sorted(choose), "report_cases": sorted(report), "independent_halves": not (choose & report),
                "criteria": CRITERIA,
                "variants": table, "chosen": chosen, "checks": checks, "admitted": bool(checks) and all(checks.values()), "rows": rows}


PAIRED = {"on_boundary": 0.90, "within_s": 0.050, "within": 0.90, "neighbours_still": 0.90}


def paired_validation(run: Run) -> dict:
    """Amendment 1. Every known-boundary clip exists with 0, 150 and 400 ms inserted at the same cut of the same two
    pieces, so the inserted silence is known as a *difference*: the 0 ms clip carries whatever quiet edge the two
    pieces have (each generated piece opens with a faint sound and a short silence), and the 150 / 400 ms clips must
    show that much more silence, at that boundary and at no neighbour. Scored for confidently aligned boundaries (both
    words above ``LOW_CONFIDENCE`` in both clips) and for the rest; replies alternate between choosing the variant and
    reporting it."""
    groups = {}
    for cid, c in run.compose.items():
        if cid in run.align:
            req = run.requests[cid]
            groups.setdefault((req["case"], c["boundary"], req["voice"]), {})[round(c["gap_s"], 2)] = cid
    case_ids = sorted({k[0] for k in groups})
    choose = set(case_ids[0::2])
    report = set(case_ids[1::2]) or set(case_ids)
    rows = []
    for (case, b, voice), by_gap in groups.items():
        if 0.0 not in by_gap:
            continue
        for variant in ("single", "dual"):
            for mode in ("sum", "longest"):
                base, _ = gaps_of(run.align[by_gap[0.0]], variant, "edges", mode)
                conf0 = run.align[by_gap[0.0]][variant]["confidence"]
                if base is None:
                    continue
                for gap, cid in by_gap.items():
                    if gap == 0.0:
                        continue
                    got, _ = gaps_of(run.align[cid], variant, "edges", mode)
                    if got is None:
                        continue
                    conf = run.align[cid][variant]["confidence"]
                    near = range(max(0, b - 2), min(len(got), b + 3))
                    rise = {k: got[k] - base[k] for k in near}
                    kept = lambda k, conf=conf, conf0=conf0: min(conf[k], conf[k + 1], conf0[k], conf0[k + 1]) >= LOW_CONFIDENCE   # what the analysis keeps
                    rows.append({"case": case, "boundary": b, "voice": voice, "kind": run.compose[cid]["boundary_kind"], "gap_s": gap, "variant": variant,
                                     "mode": mode, "added": rise[b], "on_boundary": max(rise, key=rise.get) == b, "pause": got[b] >= A.PAUSE_S - EPS,
                                     "neighbours_still": all(abs(v) <= PAIRED["within_s"] for k, v in rise.items() if k != b and kept(k)),
                                     "any_neighbour_still": all(abs(v) <= PAIRED["within_s"] for k, v in rise.items() if k != b),
                                     "sure": kept(b)})

    def score(sel):
        if not sel:
            return {"n": 0}
        err = sorted(abs(r["added"] - r["gap_s"]) for r in sel)
        return {"n": len(sel), "on_boundary": round(sum(r["on_boundary"] for r in sel) / len(sel), 4),
                    "within": round(sum(e <= PAIRED["within_s"] for e in err) / len(sel), 4), "error_median_ms": round(1000 * err[len(err) // 2]),
                    "error_p90_ms": round(1000 * err[min(len(err) - 1, int(math.ceil(0.9 * len(err))) - 1)]),  # noqa: RUF046 - kept as written, the value may be a numpy scalar
                    "neighbours_still": round(sum(r["neighbours_still"] for r in sel) / len(sel), 4),
                    "any_neighbour_still": round(sum(r["any_neighbour_still"] for r in sel) / len(sel), 4),
                    "reported_as_pause": round(sum(r["pause"] for r in sel) / len(sel), 4)}

    table = {}
    for variant in ("single", "dual"):
        for mode in ("sum", "longest"):
            mine = [r for r in rows if (r["variant"], r["mode"]) == (variant, mode)]
            table[f"{variant}/edges/{mode}"] = {
                "choose": score([r for r in mine if r["case"] in choose and r["sure"]]),
                "report": score([r for r in mine if r["case"] in report and r["sure"]]),
                "all_confident": score([r for r in mine if r["sure"]]), "low_confidence": score([r for r in mine if not r["sure"]]),
                "coverage": round(sum(r["sure"] for r in mine) / max(len(mine), 1), 4),
                "by_voice": {v: score([r for r in mine if r["voice"] == v and r["sure"]]) for v in sorted({r["voice"] for r in mine})},
                "by_kind": {k: score([r for r in mine if r["kind"] == k and r["sure"]]) for k in sorted({r["kind"] for r in mine})}}
    usable = {k: t for k, t in table.items() if t["choose"].get("n")}
    chosen = max(usable, key=lambda k: (usable[k]["choose"]["on_boundary"] + usable[k]["choose"]["within"], usable[k]["coverage"])) if usable else None
    rep = table[chosen]["report"] if chosen else {}
    checks = {"on_boundary": rep["on_boundary"] >= PAIRED["on_boundary"], "within": rep["within"] >= PAIRED["within"],
                  "neighbours_still": rep["neighbours_still"] >= PAIRED["neighbours_still"]} if rep.get("n") else {}
    return {"groups": len(groups), "choose_cases": sorted(choose), "report_cases": sorted(report), "criteria": PAIRED, "variants": table, "chosen": chosen,
                "checks": checks, "admitted": bool(checks) and all(checks.values())}


# --------------------------------------------------------------------------------------------------------- per clip
def clip_rows(run: Run, variant: str, window: str):
    """(clips, boundaries): measurements of every reply clip under the admitted aligner variant."""
    clips, bounds = [], []
    rate = run.bind.get("generator", {}).get("frame_rate")
    for rid, req in run.requests.items():
        if req["kind"] != "reply":
            continue
        src = run.source(rid)
        if src not in run.tts or src not in run.align:
            continue
        case, tts, al = run.cases[req["case"]], run.tts[src], run.align[src]
        words, syl = case["words"], case["syllables"]
        gaps, times = gaps_of(al, variant, window)
        conf = al[variant]["confidence"]
        low = [i for i, c in enumerate(conf) if c is None or c < LOW_CONFIDENCE]
        sil = [tuple(s) for s in al["silences"]]
        total = al["seconds"]
        lead = sil[0][1] if sil and sil[0][0] == 0.0 else 0.0
        trail = total - sil[-1][0] if sil and sil[-1][1] >= total - 1e-6 else 0.0
        inner = [(s, e) for s, e in sil if s > 0.0 and e < total - 1e-6]
        if gaps is not None:                                       # between the first and the last word: a faint breath before
            inner = [(s, e) for s, e in inner if s >= times[0][0] and e <= times[-1][1]]   # the first word is not a pause
        pause_time = sum(e - s for s, e in inner if e - s >= A.PAUSE_S - EPS)
        speech = total - lead - trail
        row = {"id": rid, "clip": src, "duplicate": src != rid, "case": req["case"], "kind": case["kind"], "control_of": case["control_of"],
                   "final": case["final"], "arm": req["arm"], "voice": req["voice"], "rep": req["rep"], "words": len(words), "syllables": sum(syl),
                   "seconds": round(total, 3), "speech_seconds": round(speech, 3), "pause_seconds": round(pause_time, 3),
                   "pauses": sum(1 for s, e in inner if e - s >= A.PAUSE_S - EPS), "long_pauses": sum(1 for s, e in inner if e - s >= A.LONG_PAUSE_S - EPS),
                   "articulation_rate": round(sum(syl) / max(speech - pause_time, 1e-6), 3), "total_rate": round(sum(syl) / max(speech, 1e-6), 3),
                   "frames": tts["frames"], "frame_seconds": round(tts["frames"] / rate, 3) if rate else None, "chunked": tts["chunked"],
                   "pieces": len(tts["pieces"]), "raw_seconds": round(tts["raw_seconds"], 3), "raw_lead_silence": tts["raw_lead_silence"],
                   "raw_trail_silence": tts["raw_trail_silence"], "generation_seconds": tts["generation_seconds"],
                   # a reply spoken phrase by phrase can start playing when its first phrase is ready; one call cannot
                   "first_audio_seconds": tts["pieces"][0].get("generation_seconds", tts["generation_seconds"]) if tts.get("segmented")
                   else tts["generation_seconds"],
                   "aligned": gaps is not None, "low_confidence_words": len(low), "align_score": al[variant]["score"]}
        if gaps is None:
            clips.append(row)
            continue
        joins = set(join_boundaries(words, tts["pieces"])) if len(tts["pieces"]) > 1 else set()
        counted = dict.fromkeys(CLASSES, 0)
        paused = dict.fromkeys(CLASSES, 0)
        for b, gap in zip(case["boundaries"], gaps):
            cls = boundary_class(b)
            sure = b["left"] not in low and b["right"] not in low
            gap = round(gap, 4)
            bounds.append({"id": rid, "clip": src, "duplicate": src != rid, "case": req["case"], "arm": req["arm"], "voice": req["voice"], "rep": req["rep"],
                               "index": b["index"], "cls": cls, "group_edge": b["group_edge"],
                               "switch": b["switch"], "join": b["index"] in joins, "left": words[b["left"]], "right": words[b["right"]],
                               "gap": gap, "pause": gap >= A.PAUSE_S - EPS, "long_pause": gap >= A.LONG_PAUSE_S - EPS, "sure": sure})
            counted[cls] += 1
            paused[cls] += gap >= A.PAUSE_S - EPS
        for cls in counted:
            row[f"n_{cls}"], row[f"pauses_{cls}"] = counted[cls], paused[cls]
        row["unmarked_pauses"] = sum(paused[c] for c in UNMARKED)
        row["unmarked_boundaries"] = sum(counted[c] for c in UNMARKED)
        row["marked_pauses"] = sum(paused[c] for c in MARKED)
        row["marked_boundaries"] = sum(counted[c] for c in MARKED)
        row["join_boundaries"] = len(joins)
        t = [tuple(x) for x in times]
        in_group = [i for i, g in enumerate(case["group"]) if g is not None]
        out_group = [i for i, g in enumerate(case["group"]) if g is None]

        def rate_of(idx, t=t, syl=syl):
            spoken = sum(t[i][1] - t[i][0] for i in idx)
            return round(sum(syl[i] for i in idx) / spoken, 3) if spoken > 0 else None
        row["group_word_rate"], row["context_word_rate"] = rate_of(in_group), rate_of(out_group)
        row["first_word_start"], row["last_word_end"] = round(t[0][0], 3), round(t[-1][1], 3)
        clips.append(row)
    return clips, bounds


# ------------------------------------------------------------------------------------------------------- statistics
def bootstrap(diffs: list[float], name: str, n: int = 10000) -> dict:
    """Mean paired difference over replies with a percentile interval from resampling replies."""
    d = np.asarray(diffs, dtype=float)
    if d.size == 0:
        return {"n": 0}
    rng = np.random.default_rng(rng_for("prosody_bootstrap", name).getrandbits(32))
    means = d[rng.integers(0, d.size, (n, d.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": int(d.size), "mean": round(float(d.mean()), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4),
                "positive": int((d > 0).sum()), "negative": int((d < 0).sum()), "excludes_zero": bool(lo > 0 or hi < 0)}


ONLY_SURE = True         # leave out boundaries next to a low-confidence word: on the known-boundary clips those are placed
                         # right about four times in five, the confident ones always (main() --all-boundaries keeps them)


def per_reply(bounds, arm, voice, rep, classes, field="pause", only_sure=None):
    """{case: (count of ``field`` over boundaries of ``classes``, boundaries counted)} for one arm / voice / repeat."""
    out = {}
    only_sure = ONLY_SURE if only_sure is None else only_sure
    for b in bounds:
        if (b["arm"], b["voice"], b["rep"]) != (arm, voice, rep) or b["cls"] not in classes or (only_sure and not b["sure"]):
            continue
        hit, n = out.get(b["case"], (0, 0))
        out[b["case"]] = (hit + float(b[field]), n + 1)
    return out


def contrast(bounds, clips, arm, base, voice, rep, classes, field="pause", share=False, cases=None):
    """Paired difference ``arm - base`` per reply: a count (or a share of the class's boundaries). Replies whose two
    arms are one identical clip are left out (no evidence either way)."""
    same = {(c["case"]) for c in clips if c["arm"] == arm and c["voice"] == voice and c["rep"] == rep and c["duplicate"]
            and run_base(clips, c, base)}
    a, b = per_reply(bounds, arm, voice, rep, classes, field), per_reply(bounds, base, voice, rep, classes, field)
    diffs, used = [], []
    for case in sorted(set(a) & set(b)):
        if case in same or (cases is not None and case not in cases):
            continue
        (ha, na), (hb, nb) = a[case], b[case]
        diffs.append(ha / na - hb / nb if share else ha - hb)
        used.append(case)
    return dict(bootstrap(diffs, f"{arm}|{base}|{voice}|{rep}|{'+'.join(classes)}|{field}|{share}"), cases=used, identical=sorted(same))


def pooled(fn, reps, name):
    """Average a paired difference over repeats within each reply, then bootstrap over replies. ``fn(rep)`` returns
    ({reply: difference}); a reply counts with the repeats it has."""
    per = {}
    for rep in reps:
        for case, d in fn(rep).items():
            per.setdefault(case, []).append(d)
    return dict(bootstrap([statistics.fmean(v) for _, v in sorted(per.items())], "pooled|" + name), cases=sorted(per), repeats=list(reps))


def reply_differences(bounds, clips, arm, base, voice, rep, classes, field="pause", share=False, cases=None) -> dict:
    """{reply: arm - base} for one repeat (count, or share of the class's boundaries); identical clips left out."""
    a, b = per_reply(bounds, arm, voice, rep, classes, field), per_reply(bounds, base, voice, rep, classes, field)
    same = {c["case"] for c in clips if c["arm"] == arm and c["voice"] == voice and c["rep"] == rep and c["duplicate"] and run_base(clips, c, base)}
    out = {}
    for case in set(a) & set(b):
        if case in same or (cases is not None and case not in cases):
            continue
        (ha, na), (hb, nb) = a[case], b[case]
        out[case] = ha / na - hb / nb if share else ha - hb
    return out


def run_base(clips, clip, base):
    return any(c["clip"] == clip["clip"] for c in clips if c["arm"] == base and c["case"] == clip["case"] and c["voice"] == clip["voice"]
               and c["rep"] == clip["rep"])


def clip_contrast(clips, arm, base, voice, rep, field, cases=None):
    a = {c["case"]: c for c in clips if (c["arm"], c["voice"], c["rep"]) == (arm, voice, rep)}
    b = {c["case"]: c for c in clips if (c["arm"], c["voice"], c["rep"]) == (base, voice, rep)}
    diffs, used = [], []
    for case in sorted(set(a) & set(b)):
        if a[case]["clip"] == b[case]["clip"] or a[case].get(field) is None or b[case].get(field) is None:
            continue
        if cases is not None and case not in cases:
            continue
        diffs.append(a[case][field] - b[case][field])
        used.append(case)
    return dict(bootstrap(diffs, f"clip|{arm}|{base}|{voice}|{rep}|{field}"), cases=used)


def class_table(bounds, arm, voice, rep=None, only_sure=None):
    """Per boundary class: boundaries, share with a pause, median and 90th percentile gap (ms)."""
    out = {}
    only_sure = ONLY_SURE if only_sure is None else only_sure
    for cls in CLASSES:
        g = [b["gap"] for b in bounds if b["arm"] == arm and b["voice"] == voice and b["cls"] == cls and not b["duplicate"]
             and (rep is None or b["rep"] == rep) and (b["sure"] or not only_sure)]
        if not g:
            continue
        g.sort()
        out[cls] = {"n": len(g), "pause_share": round(sum(x >= A.PAUSE_S - EPS for x in g) / len(g), 3),
                        "long_share": round(sum(x >= A.LONG_PAUSE_S - EPS for x in g) / len(g), 3), "median_ms": round(1000 * statistics.median(g)),
                        "p90_ms": round(1000 * g[min(len(g) - 1, int(math.ceil(0.9 * len(g))) - 1)])}  # noqa: RUF046 - kept as written, the value may be a numpy scalar
    return out


# arm against the arm it adds one thing to (README: the remedy pilots), besides every arm against A
STEPS = (("A_d115", "A_d085"), ("Ps", "Ms"), ("Ps", "Pc"), ("Ps", "C"), ("Qs", "Ps"), ("Rs", "Ps"),
         ("Pj", "J"), ("Fj", "Pj"), ("Fj", "Mj"), ("Gj", "Fj"), ("Gj", "Pj"), ("Pj", "Mj"), ("Bj", "Nj"), ("Bj", "Pj"), ("Bj", "Fj"),
         ("Vj", "Wj"), ("Vj", "Bj"), ("Vj", "B45"), ("B45", "B40"),
         ("At", "Am"), ("Pt", "Pj"), ("Ft", "Fj"), ("Pt", "At"), ("Ft", "At"), ("Pt", "V9"), ("Ft", "V9"), ("V9", "Pj"), ("V9", "Fj"),
         ("V9", "N9"), ("Kj", "Pj"), ("Kj", "Fj"), ("Kt", "Pt"), ("Kt", "Ft"), ("St", "Pt"), ("St", "Ft"), ("Kt", "St"),
         ("H1", "S1"), ("H1", "Pj"), ("H1", "Fj"), ("H2", "H1"), ("H2", "S1"), ("H2", "Pj"), ("H2", "Fj"), ("L1", "Pj"), ("L1", "Fj"),
         ("L1", "H1"), ("S1", "Pj"), ("S1", "Fj"),
         ("H3", "S1"), ("H3", "Pj"), ("H3", "Fj"), ("H4", "H3"), ("H4", "S1"), ("H4", "Pj"), ("H4", "Fj"), ("H5", "S1"), ("H5", "Pj"), ("H5", "Fj"),
         ("L0", "Pj"), ("L0", "Fj"), ("L3", "Pj"), ("L3", "Fj"), ("L3", "L0"), ("L0", "S1"),
         ("H6", "H3"), ("H6", "Pj"), ("H6", "Fj"), ("H6", "S1"),
         ("Ht", "At"), ("Ht", "Pt"), ("Ht", "Ft"), ("Ht", "H3"), ("H3", "At"),
         ("H4G30", "H4"), ("H4G30", "Pj"), ("H4G30", "Fj"))


def pooled_contrasts(clips, bounds) -> dict:
    """The main contrasts with the three repeats averaged within each reply (seed variation folded in)."""
    reps = sorted({c["rep"] for c in clips})
    short = {c["case"] for c in clips if c["kind"] in ("fact", "control")}
    out = {}
    for voice in sorted({c["voice"] for c in clips}):
        arms = sorted({c["arm"] for c in clips if c["voice"] == voice})
        pairs = [(arm, "A") for arm in arms if arm != "A" and not arm.endswith("_nc")]
        pairs += [(a, b) for a, b in STEPS if a in arms and b in arms]
        for arm, base in pairs:
            def diff(classes, field="pause", share=False):
                return pooled(lambda rep: reply_differences(bounds, clips, arm, base, voice, rep, classes, field, share, short), reps,  # noqa: B023 - local def, called only within the same iteration
                              f"{voice}|{arm}|{base}|{'+'.join(classes)}|{field}|{share}")  # noqa: B023 - local def, called only within the same iteration
            def clip(field):
                def one(rep):
                    a = {c["case"]: c for c in clips if (c["arm"], c["voice"], c["rep"]) == (arm, voice, rep) and c["case"] in short}  # noqa: B023 - local def, called only within the same iteration
                    b = {c["case"]: c for c in clips if (c["arm"], c["voice"], c["rep"]) == (base, voice, rep) and c["case"] in short}  # noqa: B023 - local def, called only within the same iteration
                    return {k: a[k][field] - b[k][field] for k in set(a) & set(b)
                            if a[k]["clip"] != b[k]["clip"] and a[k].get(field) is not None and b[k].get(field) is not None}
                return pooled(one, reps, f"{voice}|{arm}|{base}|clip|{field}")  # noqa: B023 - local def, called only within the same iteration
            out.setdefault(voice, {})[f"{arm} - {base}"] = {
                "unmarked_pauses": diff(UNMARKED), "marked_pause_share": diff(MARKED, share=True), "marked_gap": diff(MARKED, "gap", True),
                "group_edge_pauses": diff(("group_edge",)), "inside_group_pauses": diff(("inside_group",)), "glued_gap": diff(("glued",), "gap", True),
                "lost_mark_pause_share": diff(LOST, share=True), "articulation_rate": clip("articulation_rate"), "seconds": clip("seconds")}
    return out


def length_table(clips, bounds):
    """Arm A (and the no-chunk arm) by reply length, all repeats: where the pauses are."""
    kinds = (("single replies", ("fact", "control")), ("medium, one pass", ("medium",)), ("over-length", ("long",)))
    rows = []
    for voice in sorted({c["voice"] for c in clips}):
        for arm in ("A", "A_nc"):
            for label, ks in kinds:
                cs = [c for c in clips if c["voice"] == voice and c["arm"] == arm and c["kind"] in ks and c["aligned"]]
                ids = {c["id"] for c in cs}
                bs = [b for b in bounds if b["id"] in ids and (b["sure"] or not ONLY_SURE)]
                if not cs or not bs:
                    continue
                un = [b for b in bs if b["cls"] in UNMARKED]
                mk = [b for b in bs if b["cls"] in MARKED]
                rows.append({"voice": voice, "arm": arm, "length": label, "clips": len(cs), "seconds": statistics.fmean(c["seconds"] for c in cs),
                                 "articulation": statistics.fmean(c["articulation_rate"] for c in cs),
                                 "unmarked_per_reply": sum(b["pause"] for b in un) / len(cs), "unmarked_share": sum(b["pause"] for b in un) / max(len(un), 1),
                                 "at_group_edge": sum(b["pause"] for b in un if b["cls"] == "group_edge"), "unmarked_pauses": sum(b["pause"] for b in un),
                                 "marks": len(mk), "marks_paused": sum(b["pause"] for b in mk) / max(len(mk), 1),
                                 "joins": sum(b["join"] for b in bs), "covered": len(bs) / max(sum(1 for b in bounds if b["id"] in ids), 1)})
    return rows


def contrasts(run: Run, clips, bounds) -> dict:
    voices = sorted({c["voice"] for c in clips})
    arms = sorted({c["arm"] for c in clips})
    short = {c["case"] for c in clips if c["kind"] in ("fact", "control")}
    out = {}
    for voice in voices:
        v = out.setdefault(voice, {})
        for arm in arms:
            if arm == "A":
                continue
            base = "A" if not arm.endswith("_nc") else arm[:-3]
            scope = short if not arm.endswith("_nc") else None
            if arm == "A_d115":
                v["A_d115 - A_d085"] = {
                    "unmarked_pauses": contrast(bounds, clips, "A_d115", "A_d085", voice, 0, UNMARKED, cases=scope),
                    "marked_pause_share": contrast(bounds, clips, "A_d115", "A_d085", voice, 0, MARKED, share=True, cases=scope),
                    "articulation_rate": clip_contrast(clips, "A_d115", "A_d085", voice, 0, "articulation_rate", scope)}
            v[f"{arm} - {base}"] = {
                "unmarked_pauses": contrast(bounds, clips, arm, base, voice, 0, UNMARKED, cases=scope),
                "inside_group_pauses": contrast(bounds, clips, arm, base, voice, 0, ("inside_group",), cases=scope),
                "glued_gap": contrast(bounds, clips, arm, base, voice, 0, ("glued",), field="gap", share=True, cases=scope),
                "glued_pause_share": contrast(bounds, clips, arm, base, voice, 0, ("glued",), share=True, cases=scope),
                "marked_pause_share": contrast(bounds, clips, arm, base, voice, 0, MARKED, share=True, cases=scope),
                "marked_gap": contrast(bounds, clips, arm, base, voice, 0, MARKED, field="gap", share=True, cases=scope),
                "articulation_rate": clip_contrast(clips, arm, base, voice, 0, "articulation_rate", scope),
                "seconds": clip_contrast(clips, arm, base, voice, 0, "seconds", scope),
                "pause_seconds": clip_contrast(clips, arm, base, voice, 0, "pause_seconds", scope)}
    return out


# ------------------------------------------------------------------------------------------------------------ report
def write_csv(path, rows):
    import csv
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fmt(c):
    if not c or not c.get("n"):
        return "no paired replies"
    return f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] (n={c['n']}, +{c['positive']}/−{c['negative']})"


def tables(run: Run, val, clips, bounds, con) -> str:
    lines = [f"# {run.bind.get('design', run.out.name)}: measured acoustic effects (not a naturalness score)", ""]
    lines += ["## Aligner admission", "", f"Composites: {val['composites']}. Chosen on {val['choose_cases']}, reported on {val['report_cases']}.", "",
              "| variant | half | clips | edge median (ms) | edge p90 (ms) | inserted silence at the true boundary | measured within 50 ms | no pause at a 0 ms cut |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, t in val["variants"].items():
        for half in ("choose", "report"):
            s = t[half]
            if s.get("aligned"):
                lines.append(f"| {name}{' **chosen**' if name == val['chosen'] else ''} | {half} | {s['aligned']}/{s['clips']} | "
                             f"{1000 * s['edge_median_s']:.0f} | {1000 * s['edge_p90_s']:.0f} | {s['attributed']:.2f} ({s['inserted']}) | "
                             f"{s['measured_within']:.2f} | {s['no_false_pause']:.2f} ({s['zero_cuts']}) |")
    lines += ["", f"As first declared (longest single silence, absolute edges): admitted **{val['admitted']}** {val['checks']}", ""]
    pv = val.get("paired")
    if pv:
        lines += ["### Amendment 1: the inserted silence as a difference against the 0 ms clip of the same two pieces", "",
                  f"{pv['groups']} cuts. Chosen on {pv['choose_cases']}, reported on {pv['report_cases']}; confidently aligned boundaries.", "",
                  "| variant | part | n | increase on the true boundary | within 50 ms of the inserted silence | error median / p90 (ms) | kept neighbours unchanged (any neighbour) | coverage |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for name, t in pv["variants"].items():
            for part in ("choose", "report", "low_confidence"):
                x = t[part]
                if x.get("n"):
                    lines.append(f"| {name}{' **chosen**' if name == pv['chosen'] else ''} | {part} | {x['n']} | {x['on_boundary']:.2f} | {x['within']:.2f} | "
                                 f"{x['error_median_ms']} / {x['error_p90_ms']} | {x['neighbours_still']:.2f} ({x['any_neighbour_still']:.2f}) | {t['coverage']:.2f} |")
        lines += ["", f"Amended admission: **{pv['admitted']}** {pv['checks']}", ""]
    if not clips:
        return "\n".join(lines) + "\n"
    for voice in sorted({c["voice"] for c in clips}):
        lines += [f"## {voice}", ""]
        arms = sorted({c["arm"] for c in clips if c["voice"] == voice})
        lines += ["### Single replies (fact and control; repeat 0; means over replies)", "",
                  "| arm | replies | seconds | frames (s) | pauses ≥150 ms | unmarked pauses | marked boundaries with a pause | articulation (syl/s) | group / context word rate | raw edge silence (s) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm in arms:
            cs = [c for c in clips if c["arm"] == arm and c["voice"] == voice and c["rep"] == 0 and c["aligned"] and c["kind"] in ("fact", "control")]
            if not cs:
                continue
            mean = lambda k, cs=cs: statistics.fmean([c[k] for c in cs if c.get(k) is not None]) if any(c.get(k) is not None for c in cs) else float("nan")
            marked = sum(c["marked_pauses"] for c in cs) / max(sum(c["marked_boundaries"] for c in cs), 1)
            lines.append(f"| {arm} | {len(cs)} | {mean('seconds'):.2f} | {mean('frame_seconds'):.2f} | {mean('pauses'):.2f} | "
                         f"{mean('unmarked_pauses'):.2f} | {marked:.2f} | {mean('articulation_rate'):.2f} | "
                         f"{mean('group_word_rate'):.2f} / {mean('context_word_rate'):.2f} | {mean('raw_lead_silence') + mean('raw_trail_silence'):.2f} |")
        lines += ["", "### Gap by boundary class (single replies, all repeats; share with a pause ≥150 ms, median / p90 gap in ms, n)", "",
                  "| arm | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
        short_ids = {c["id"] for c in clips if c["kind"] in ("fact", "control")}
        for arm in arms:
            t = class_table([b for b in bounds if b["id"] in short_ids], arm, voice)
            if not t:
                continue
            cell = lambda k, t=t: f"{t[k]['pause_share']:.2f}, {t[k]['median_ms']}/{t[k]['p90_ms']}, {t[k]['n']}" if k in t else "–"
            lines.append(f"| {arm} | " + " | ".join(cell(k) for k in CLASSES) + " |")
        lines += ["", "### Paired differences at repeat 0 (mean [95% bootstrap interval over replies])", ""]
        for name, c in con.get(voice, {}).items():
            lines.append(f"- **{name}**: " + "; ".join(f"{k} {fmt(v)}" for k, v in c.items()))
        lines += ["", "### The same with the repeats averaged within each reply (single replies)", ""]
        for name, c in pooled_contrasts(clips, bounds).get(voice, {}).items():
            lines.append(f"- **{name}**: " + "; ".join(f"{k} {fmt(v)}" for k, v in c.items()))
        lines.append("")
    rows = length_table(clips, bounds)
    if rows:
        lines += ["## By reply length (all repeats)", "",
                  "| voice | arm | length | clips | seconds | articulation (syl/s) | unmarked pauses per reply | share of unmarked boundaries | of them at a group edge | marks with a pause | generator joins | boundaries kept |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['voice']} | {r['arm']} | {r['length']} | {r['clips']} | {r['seconds']:.1f} | {r['articulation']:.2f} | {r['unmarked_per_reply']:.2f} | "
                         f"{r['unmarked_share']:.3f} | {r['at_group_edge']}/{r['unmarked_pauses']} | {r['marks_paused']:.2f} ({r['marks']}) | {r['joins']} | {r['covered']:.2f} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--variant", help="aligner variant as 'single/edges'; default: the admitted choice")
    p.add_argument("--all-boundaries", action="store_true", help="keep boundaries next to a low-confidence word (a sensitivity check)")
    p.add_argument("--floor", type=float, help="find silences again at this floor (dB below the speech level, e.g. -30); writes measures_floor<N>/")
    a = p.parse_args()
    global ONLY_SURE, GAP_MODE
    ONLY_SURE = not a.all_boundaries
    run = Run(a.out)
    dest = a.out / (("measures" if a.floor is None else f"measures_floor{abs(int(a.floor))}") + ("_all" if a.all_boundaries else ""))
    if a.floor is not None:
        run.redo_silences(a.floor)
    dest.mkdir(exist_ok=True)
    val = validation(run)
    val["paired"] = paired_validation(run)
    (dest / "validation.json").write_text(json.dumps(val, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    chosen = a.variant or val["paired"]["chosen"] or val["chosen"]
    clips, bounds, con = [], [], {}
    if chosen:
        variant, window = chosen.split("/")[:2]
        if len(chosen.split("/")) > 2:
            GAP_MODE = chosen.split("/")[2]
        clips, bounds = clip_rows(run, variant, window)
        con = contrasts(run, clips, bounds)
        write_csv(dest / "clips.csv", clips)
        write_csv(dest / "boundaries.csv", bounds)
        (dest / "contrasts.json").write_text(json.dumps(con, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        (dest / "pooled.json").write_text(json.dumps(pooled_contrasts(clips, bounds), ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                                          encoding="utf-8")
    text = tables(run, val, clips, bounds, con)
    if chosen and run.asr:
        from eval.experiments.prosody_research import secondary
        asr = secondary.asr_rows(run)
        f0 = secondary.f0_rows(run, chosen.split("/")[0])
        write_csv(dest / "asr.csv", asr)
        if f0:
            write_csv(dest / "f0.csv", f0)
        text += secondary.tables(run, asr, f0, clips)
    (dest / "tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
