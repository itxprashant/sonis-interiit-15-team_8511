"""The P6 rule (README "P6 extrinsic gate", Amendment P6-1), applied mechanically to a measured ``p6_hi_v1`` run.

    python -m eval.experiments.prosody_goal.p6_rule <run out> --speaker <speaker.jsonl> [--max-n 120]

``<run out>`` is the run's ``out`` folder after ``prosody_research.measure`` (reads ``requests.jsonl`` and ``measures/{clips,boundaries,asr}.csv``).
``--speaker`` is Part 2's speaker check (``speaker_check.py`` output, one JSON row per clip) and is optional: when given, F3 (voice kept: ECAPA
arm - reference arm, paired lower bound >= -0.03, no clip under 0.5) is reported beside the P6 criteria, per voice; it is not a P6 criterion.

Per voice, PP against R, paired over replies, the three seeds averaged within a reply, 95% bootstrap over replies (``measure.bootstrap``: 10,000
resamples, seed 4 through ``shared.rng``):
  facts heard         share of the reply's facts the benchmark judge heard; non-inferior: lower bound of PP - R >= -0.05 (Amendment P6-1)
  unplanned pauses    per reply: pauses >= 150 ms at an unmarked boundary (``measure.UNMARKED``, confidently aligned) that is no planned cut of the
                      arm's own plan (``planned_cuts`` of its request); upper bound of PP - R <= +0.15
  marks with a pause  share of the reply's marked boundaries (minor, major) with a pause >= 150 ms; lower bound of PP - R >= -0.02
Reported, not gated: generation seconds and first audio per reply (PP - R, and each arm), planned cuts per reply, A as a reference.
Sample size (README P6): n = ((1.96 + 1.28) * sd / margin)^2 with this run's own SD of the reply-level paired differences, per criterion; a
criterion with n > ``--max-n`` (120) is "underpowered: reported, not gated". A voice PASSES when all three criteria hold and none is
underpowered; it FAILS when a gated criterion does not hold; otherwise it is "not gated" (underpowered, nothing violated). P6 passes when the
Part 2 speaker and at least two of the three held-out slow voices pass; it fails when that can no longer happen; otherwise it is "not decided".
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from eval.experiments.prosody_research import measure as M

Z_ALPHA, Z_BETA = 1.96, 1.28
MARGIN = {"facts": 0.05, "unplanned": 0.15, "marks": 0.02}                  # Amendment P6-1 / README P6
MAX_N = 120
UNMARKED, MARKED = set(M.UNMARKED), set(M.MARKED)
PART2 = "member_k_pvcmix"
F3 = {"lower_bound": -0.03, "floor": 0.5}


# ------------------------------------------------------------------------------------------------------------ loading
def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def flag(x) -> bool:
    return str(x) == "True"


class Run:
    """The measured run: requests (planned cuts), per-clip rows, per-boundary rows, per-clip fact counts."""

    def __init__(self, out):
        out = Path(out)
        self.requests = {r["id"]: r for r in M.read_jsonl(out / "requests.jsonl")}
        d = out / "measures"
        self.clips = read_csv(d / "clips.csv")
        self.bounds = read_csv(d / "boundaries.csv")
        self.asr = read_csv(d / "asr.csv")


def planned(run: Run, rid: str) -> set[int]:
    return set(run.requests[rid].get("planned_cuts") or [])


# ------------------------------------------------------------------------------------------ per (arm, voice, case, rep)
def tables(run: Run) -> dict:
    """{(arm, voice): {metric: {case: {rep: value}}}} plus the clip a request resolves to (``clip``) for identity checks."""
    t: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for r in run.asr:
        if int(r["facts"]):
            t[(r["arm"], r["voice"])]["facts"][r["case"]][int(r["rep"])] = int(r["facts_heard"]) / int(r["facts"])
    count, marks = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    seen = set()
    for b in run.bounds:
        key = (b["arm"], b["voice"], b["case"], int(b["rep"]))
        seen.add(key)
        if not flag(b["sure"]):
            continue
        if b["cls"] in UNMARKED and flag(b["pause"]) and int(b["index"]) not in planned(run, b["id"]):
            count[key][0] += 1
        if b["cls"] in MARKED:
            marks[key][1] += 1
            marks[key][0] += flag(b["pause"])
    for arm, voice, case, rep in seen:
        t[(arm, voice)]["unplanned"][case][rep] = count[(arm, voice, case, rep)][0]
        h, n = marks[(arm, voice, case, rep)]
        if n:
            t[(arm, voice)]["marks"][case][rep] = h / n
    for c in run.clips:
        k = (c["arm"], c["voice"])
        for metric, col in (("gen_s", "generation_seconds"), ("first_s", "first_audio_seconds")):
            if c.get(col) not in (None, ""):
                t[k][metric][c["case"]][int(c["rep"])] = float(c[col])
        t[k]["clip"][c["case"]][int(c["rep"])] = c["clip"]
    return t


def per_reply(by_case: dict) -> dict:
    return {case: statistics.fmean(v.values()) for case, v in by_case.items() if v}


def identical(t: dict, arm: str, base: str, voice: str) -> set[str]:
    """Replies whose two arms are one and the same clip in every seed (no evidence either way; ``measure.contrast`` leaves them out)."""
    a, b = t[(arm, voice)]["clip"], t[(base, voice)]["clip"]
    return {case for case in set(a) & set(b) if a[case] and all(a[case].get(r) == b[case].get(r) for r in a[case])}


def paired(t: dict, arm: str, base: str, voice: str, metric: str) -> dict[str, float]:
    a, b = per_reply(t[(arm, voice)][metric]), per_reply(t[(base, voice)][metric])
    skip = identical(t, arm, base, voice)
    return {c: a[c] - b[c] for c in sorted(set(a) & set(b)) if c not in skip}


def needed(diffs, margin: float) -> int | None:
    if len(diffs) < 2:
        return None
    sd = statistics.stdev(diffs)
    return math.ceil(((Z_ALPHA + Z_BETA) * sd / margin) ** 2)


def summary(diffs: dict[str, float], name: str, margin: float | None = None, max_n: int = MAX_N) -> dict:
    """measure.bootstrap of the paired differences, with this run's own SD and the replies the criterion needs."""
    d = list(diffs.values())
    out = dict(M.bootstrap(d, name), sd=round(statistics.stdev(d), 4) if len(d) > 1 else None)
    if margin is not None:
        out["n_needed"] = needed(d, margin)
        out["underpowered"] = out["n_needed"] is None or out["n_needed"] > max_n
    return out


# --------------------------------------------------------------------------------------------------------- the verdicts
def criteria(t: dict, voice: str, arm: str = "PP", base: str = "R", max_n: int = MAX_N) -> dict:
    """{criterion: summary + holds} for one voice."""
    out = {}
    for name, metric, margin in (("facts", "facts", MARGIN["facts"]), ("unplanned", "unplanned", MARGIN["unplanned"]), ("marks", "marks", MARGIN["marks"])):
        s = summary(paired(t, arm, base, voice, metric), f"p6|{arm}|{base}|{voice}|{name}", margin, max_n)
        if s["n"]:
            s["holds"] = bool(s["hi"] <= margin) if name == "unplanned" else bool(s["lo"] >= -margin)
        else:
            s["holds"], s["underpowered"] = None, True
        out[name] = s
    return out


def voice_status(c: dict) -> str:
    gated = [v for v in c.values() if not v.get("underpowered")]
    if any(v["holds"] is False for v in gated):
        return "FAIL"
    if len(gated) == len(c) and all(v["holds"] for v in gated):
        return "PASS"
    return "NOT GATED"


def overall(status: dict[str, str]) -> str:
    """P6 over voices: the Part 2 speaker passes and >= 2 of the 3 held-out slow voices pass."""
    fast = [v for v in status if v.startswith(PART2)]
    slow = [v for v in status if not v.startswith(PART2)]
    ok = lambda vs, st: sum(status[v] == st for v in vs)
    if ok(fast, "PASS") == len(fast) and fast and ok(slow, "PASS") >= 2:
        return "PASS"
    undecided = lambda vs: sum(status[v] == "NOT GATED" for v in vs)
    if (fast and ok(fast, "FAIL")) or ok(slow, "PASS") + undecided(slow) < 2:
        return "FAIL"
    return "NOT DECIDED"


def f3(rows: list[dict], run: Run, arm: str, base: str, voice: str) -> dict | None:
    """Voice kept (README F3) from a speaker-check export: [{id, similarity}] (one per clip); ECAPA cosine to the enrollment
    (``similarity_enrollment`` where the check wrote it: the Part 2 speaker; else ``similarity``, to the prompt as served)."""
    sim = {r["id"]: float(r.get("similarity_enrollment", r.get("similarity"))) for r in rows if r.get("similarity_enrollment", r.get("similarity")) is not None}
    by = {a: defaultdict(list) for a in (arm, base)}
    for c in run.clips:
        if c["voice"] == voice and c["arm"] in by and c["id"] in sim:
            by[c["arm"]][c["case"]].append(sim[c["id"]])
    cases = sorted(set(by[arm]) & set(by[base]))
    if not cases:
        return None
    s = M.bootstrap([statistics.fmean(by[arm][c]) - statistics.fmean(by[base][c]) for c in cases], f"p6|f3|{arm}|{base}|{voice}")
    low = min(min(v) for a in by.values() for v in a.values())
    s.update(min_clip=round(low, 3), holds=bool(s["lo"] >= F3["lower_bound"] and low >= F3["floor"]))
    return s


# ---------------------------------------------------------------------------------------------------------------- report
def fmt(s: dict) -> str:
    return "n=0" if not s.get("n") else f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] (n={s['n']})"


def arm_means(t: dict, arm: str, voice: str, metric: str):
    v = per_reply(t[(arm, voice)][metric])
    return statistics.fmean(v.values()) if v else None


def mean_cuts(run: Run, arm: str, voice: str):
    cuts = [len(r.get("planned_cuts") or []) for r in run.requests.values() if r["arm"] == arm and r["voice"] == voice and r["rep"] == 0]
    return statistics.fmean(cuts) if cuts else None


def report(run: Run, arm: str = "PP", base: str = "R", max_n: int = MAX_N, speaker_rows: list[dict] | None = None, title: str = "P6") -> tuple[str, dict]:
    t = tables(run)
    voices = sorted({v for a, v in t}, key=lambda v: (not v.startswith(PART2), v))
    res, status, lines = {}, {}, []
    f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
    lines.append(f"# {title}: {arm} against {base}, paired over replies (seeds averaged), 95% bootstrap over replies, 10,000 resamples\n")
    lines.append(f"Margins: facts lower bound >= -{MARGIN['facts']}, unplanned pauses upper bound <= +{MARGIN['unplanned']}, marks with a pause "
                 f"lower bound >= -{MARGIN['marks']}. n needed = ((1.96 + 1.28) * sd / margin)^2 with this run's SD; underpowered above {max_n}.\n")
    lines.append("| voice | criterion | PP - R | SD | n needed | status |\n|---|---|---|---|---|---|")
    for v in voices:
        c = criteria(t, v, arm, base, max_n)
        status[v] = voice_status(c)
        res[v] = {"criteria": c, "status": status[v]}
        for name, s in c.items():
            tag = "underpowered: reported, not gated" if s.get("underpowered") else ("holds" if s["holds"] else "FAILS")
            lines.append(f"| {v} | {name} | {fmt(s)} | {f(s.get('sd'), 3)} | {s.get('n_needed')} | {tag} |")
    lines.append("\n| voice | arm | facts share | unplanned / reply | marks with a pause | planned cuts / reply | generation s | first audio s |\n|---|---|---|---|---|---|---|---|")
    for v in voices:
        for a in ("A", base, arm):
            if (a, v) in t:
                lines.append(f"| {v} | {a} | {f(arm_means(t, a, v, 'facts'), 3)} | {f(arm_means(t, a, v, 'unplanned'), 3)} | {f(arm_means(t, a, v, 'marks'), 3)} "
                             f"| {f(mean_cuts(run, a, v))} | {f(arm_means(t, a, v, 'gen_s'), 2)} | {f(arm_means(t, a, v, 'first_s'), 2)} |")
    lines.append(f"\nCost, {arm} - {base} (paired over replies; reported, not gated):\n\n| voice | generation s | first audio s |\n|---|---|---|")
    for v in voices:
        g, fa = (summary(paired(t, arm, base, v, m), f"p6|{arm}|{base}|{v}|{m}") for m in ("gen_s", "first_s"))
        res[v]["generation_seconds"], res[v]["first_audio_seconds"] = g, fa
        lines.append(f"| {v} | {fmt(g)} | {fmt(fa)} |")
    lines.append(f"\nReference, {arm} - A (facts share, paired; reported only):")
    for v in voices:
        s = summary(paired(t, arm, "A", v, "facts"), f"p6|{arm}|A|{v}|facts") if ("A", v) in t else {"n": 0}
        res[v]["facts_vs_A"] = s
        lines.append(f"- {v}: {fmt(s)}")
    pooled = {}
    for metric in ("facts", "unplanned", "marks"):
        by_case = defaultdict(list)
        for v in voices:
            for case, d in paired(t, arm, base, v, metric).items():
                by_case[case].append(d)
        pooled[metric] = summary({c: statistics.fmean(d) for c, d in by_case.items()}, f"p6|{arm}|{base}|pooled|{metric}")
    lines.append("\nPooled over voices (reported, never gated): " + "; ".join(f"{m} {fmt(s)}" for m, s in pooled.items()))
    if speaker_rows is not None:
        lines.append(f"\nF3 (voice kept, {arm} - {base}; reported beside the criteria):")
        for v in voices:
            s = f3(speaker_rows, run, arm, base, v)
            res[v]["f3"] = s
            lines.append(f"- {v}: " + ("no speaker rows" if s is None else f"{fmt(s)}, lowest clip {s['min_clip']}: {'holds' if s['holds'] else 'FAILS'}"))
    verdict = overall(status)
    lines.append("")
    for v in voices:
        why = ", ".join(f"{k} underpowered (n needed {s['n_needed']})" for k, s in res[v]["criteria"].items() if s.get("underpowered"))
        lines.append(f"{title} hi voice {v}: {status[v]}" + (f" ({why})" if why else ""))
    lines.append(f"{title} hi: {verdict} (Part 2 speaker passes and >= 2 of 3 held-out slow voices pass). Tamil: P not admitted (P5 failed), not run. "
                 f"Gates run: {3 * len(voices)} criteria over {len(voices)} voices, no multiplicity correction.")
    return "\n".join(lines) + "\n", {"voices": res, "status": status, "verdict": verdict, "pooled": pooled}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--speaker", type=Path, help="speaker_check export (JSONL: id, similarity)")
    p.add_argument("--max-n", type=int, default=MAX_N)
    a = p.parse_args(argv)
    rows = M.read_jsonl(a.speaker) if a.speaker else None
    text, data = report(Run(a.out), max_n=a.max_n, speaker_rows=rows)
    (a.out / "measures" / "p6_rule.md").write_text(text, encoding="utf-8")
    (a.out / "measures" / "p6_rule.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
