"""The S5 rule (README "S5 confirmation", Amendment S5-1), applied mechanically to a measured ``s5_<lang>_v1`` run.

    python -m eval.experiments.prosody_goal.s5_rule <run out> [--speaker <speaker.jsonl>] [--lang hi|ta]

``<run out>`` is the run's ``out`` folder after ``prosody_research.measure`` (reads ``requests.jsonl`` and ``measures/{clips,boundaries,asr}.csv``).
``--speaker`` is Part 2's speaker check (``speaker_check.py`` output, one JSON row per clip); without it F3 is "not run" and does not enter the verdict.

Each of B and C1 against A, voice by voice, by the study's ``confirm.py`` criteria (single replies = kinds fact and control; 15-25 s messages = medium):
  1  facts heard, single   X hears no more than 2 fewer than A (totals over the voice's single replies and seeds, as confirm.py)
  2  unplanned pauses      per reply: pauses >= 150 ms at an unmarked boundary (``measure.UNMARKED``, confidently aligned) that is no planned cut of the arm's own
                           plan (``planned_cuts`` of its request); X - A, upper bound of the 95% bootstrap over replies (seeds averaged) <= +0.15
  3  pauses inside a fact  per reply: pauses >= 150 ms at a boundary inside a protected group (``inside_group``); X - A upper bound <= +0.10
  5  facts heard, 15 s+    X's total over the voice's messages not below A's
  F3 voice kept            when --speaker is given: ECAPA X - A paired lower bound >= -0.03, no clip under 0.5 (``p6_rule.f3``)
A voice holds when every one of these that ran holds. A language is CONFIRMED for X when the Part 2 speaker holds and at least 2 of the 3 held-out slow
voices hold. C1 against B is reported (facts, unplanned and inside-fact pauses, generation seconds), never gated; "beats B on" lists where the pooled
interval over voices excludes zero in the better direction ("a path that is confirmed and beats B on no criterion is not wired").
Intervals: ``measure.bootstrap``, 10,000 resamples, seed 4 through ``shared.rng``; a reply whose two arms are one and the same clip in every seed is left
out of a paired interval (no evidence either way); two arms identical in every reply hold trivially (reported as identical).
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from eval.experiments.prosody_goal import p6_rule as R
from eval.experiments.prosody_research import measure as M

SINGLE, MESSAGES = ("fact", "control"), ("medium", "long")
MARGIN = {"facts_single": 2, "unplanned": 0.15, "inside": 0.10}
ARMS = ("B", "C1")
PART2 = R.PART2
MIN_SLOW = 2


def tables(run: R.Run) -> dict:
    """``p6_rule.tables`` plus ``inside``: per (arm, voice) and reply, the pauses >= 150 ms at a confidently aligned boundary inside a protected group."""
    t = R.tables(run)
    count, seen = defaultdict(int), set()
    for b in run.bounds:
        key = (b["arm"], b["voice"], b["case"], int(b["rep"]))
        seen.add(key)
        if R.flag(b["sure"]) and b["cls"] == "inside_group" and R.flag(b["pause"]):
            count[key] += 1
    for arm, voice, case, rep in seen:
        t[(arm, voice)]["inside"][case][rep] = count[(arm, voice, case, rep)]
    return t


def total(run: R.Run, arm: str, voice: str, kinds: tuple, key: str) -> int:
    return sum(int(r[key]) for r in run.asr if r["arm"] == arm and r["voice"] == voice and r["kind"] in kinds)


def interval(t: dict, arm: str, base: str, voice: str, metric: str, name: str) -> dict:
    """Paired X - base over replies; ``identical`` when both arms have the replies but every one is the same clip."""
    s = R.summary(R.paired(t, arm, base, voice, metric), name)
    a, b = R.per_reply(t[(arm, voice)][metric]), R.per_reply(t[(base, voice)][metric])
    s["identical"] = not s["n"] and bool(set(a) & set(b))
    return s


def fmt(s: dict) -> str:
    return "identical clips" if s.get("identical") else R.fmt(s)


def holds_upper(s: dict, margin: float) -> bool | None:
    return True if s.get("identical") else (bool(s["hi"] <= margin) if s["n"] else None)


def judge(run: R.Run, t: dict, arm: str, voice: str, speaker_rows: list[dict] | None = None, base: str = "A") -> dict:
    """{criterion: dict(holds, text)} of ``arm`` against ``base`` in one voice (holds None: not measurable or not run)."""
    xa, aa = total(run, arm, voice, SINGLE, "facts_heard"), total(run, base, voice, SINGLE, "facts_heard")
    n = total(run, arm, voice, SINGLE, "facts")
    xl, al = total(run, arm, voice, MESSAGES, "facts_heard"), total(run, base, voice, MESSAGES, "facts_heard")
    nl = total(run, arm, voice, MESSAGES, "facts")
    two = interval(t, arm, base, voice, "unplanned", f"s5|{arm}|{base}|{voice}|unplanned")
    three = interval(t, arm, base, voice, "inside", f"s5|{arm}|{base}|{voice}|inside")
    out = {
        "1 facts heard, single": {"holds": bool(n) and xa >= aa - MARGIN["facts_single"], "text": f"{xa} against {aa} of {n}"},
        "2 unplanned pauses": {"holds": holds_upper(two, MARGIN["unplanned"]), "text": fmt(two), "stat": two},
        "3 pauses inside a fact": {"holds": holds_upper(three, MARGIN["inside"]), "text": fmt(three), "stat": three},
        "5 facts heard, 15 s and more": {"holds": bool(nl) and xl >= al, "text": f"{xl} against {al} of {nl}"},
    }
    if speaker_rows is None:
        out["F3 voice kept"] = {"holds": None, "text": "not run"}
    else:
        s = R.f3(speaker_rows, run, arm, base, voice)
        out["F3 voice kept"] = {"holds": None, "text": "no speaker rows"} if s is None else \
            {"holds": s["holds"], "text": f"{R.fmt(s)}, lowest clip {s['min_clip']}", "stat": s}
    return out


def voice_holds(crit: dict) -> bool:
    return all(c["holds"] for c in crit.values() if c["holds"] is not None) and all(
        c["holds"] is not None for k, c in crit.items() if k[0] in "1235")


def verdict(holds: dict[str, bool]) -> bool:
    fast = [v for v in holds if v.startswith(PART2)]
    slow = [v for v in holds if not v.startswith(PART2)]
    return bool(fast) and all(holds[v] for v in fast) and sum(holds[v] for v in slow) >= MIN_SLOW


GOOD = {"facts": ("lo", ">", 0.0), "unplanned": ("hi", "<", 0.0), "inside": ("hi", "<", 0.0)}


def beats(pooled: dict) -> list[str]:
    """Metrics where the pooled C1 - B interval excludes zero in the better direction (more facts heard; fewer unplanned or inside pauses)."""
    out = []
    for m, s in pooled.items():
        if not s.get("n"):
            continue
        bound, op, ref = GOOD[m]
        if (s[bound] > ref) if op == ">" else (s[bound] < ref):
            out.append(m)
    return out


def compare(t: dict, voices: list[str], arm: str, base: str) -> tuple[dict, dict]:
    """(per voice {metric: summary}, pooled over voices {metric: summary}) of ``arm`` - ``base``."""
    per, pooled = {}, {}
    for v in voices:
        per[v] = {m: interval(t, arm, base, v, m, f"s5|{arm}|{base}|{v}|{m}") for m in ("facts", "unplanned", "inside", "gen_s")}
    for m in ("facts", "unplanned", "inside"):
        by_case = defaultdict(list)
        for v in voices:
            for case, d in R.paired(t, arm, base, v, m).items():
                by_case[case].append(d)
        pooled[m] = R.summary({c: statistics.fmean(d) for c, d in by_case.items()}, f"s5|{arm}|{base}|pooled|{m}")
    return per, pooled


def report(run: R.Run, speaker_rows: list[dict] | None = None, lang: str = "?") -> tuple[str, dict]:
    t = tables(run)
    voices = sorted({v for a, v in t}, key=lambda v: (not v.startswith(PART2), v))
    f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
    lines, data, holds = [f"# S5 {lang}: B and C1 against A (Amendment S5-1), 95% bootstrap over replies, seeds averaged\n"], {}, {}
    for arm in ARMS:
        crit = {v: judge(run, t, arm, v, speaker_rows) for v in voices}
        holds[arm] = {v: voice_holds(c) for v, c in crit.items()}
        data[arm] = {"voices": {v: {k: {x: y for x, y in c.items() if x != "stat"} for k, c in cs.items()} for v, cs in crit.items()}, "holds": holds[arm]}
        names = list(next(iter(crit.values())))
        lines += [f"**{arm} against A** (margins: facts -2 of the voice's single total; unplanned <= +{MARGIN['unplanned']}; inside a fact <= +{MARGIN['inside']})\n",
                  "| criterion | " + " | ".join(voices) + " |", "|---|" + "---|" * len(voices)]
        for name in names:
            cells = [crit[v][name]["text"] + ("" if crit[v][name]["holds"] is None else (": holds" if crit[v][name]["holds"] else ": **fails**")) for v in voices]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    per, pooled = compare(t, voices, "C1", "B")
    data["C1 - B"] = {"voices": {v: {m: s for m, s in d.items()} for v, d in per.items()}, "pooled": pooled}
    lines += ["**C1 against B** (reported, not gated)\n", "| voice | facts share | unplanned / reply | inside a fact / reply | generation s |", "|---|---|---|---|---|"]
    for v in voices:
        lines.append(f"| {v} | " + " | ".join(fmt(per[v][m]) for m in ("facts", "unplanned", "inside", "gen_s")) + " |")
    lines.append("\nPooled over voices: " + "; ".join(f"{m} {fmt(s)}" for m, s in pooled.items()))
    wins = beats(pooled)
    lines += ["", "| voice | arm | facts share | unplanned / reply | inside a fact / reply | marks with a pause | planned cuts / reply | generation s |", "|---|---|---|---|---|---|---|---|"]
    for v in voices:
        for a in ("A", "B", "C1"):
            if (a, v) in t:
                lines.append(f"| {v} | {a} | {f(R.arm_means(t, a, v, 'facts'), 3)} | {f(R.arm_means(t, a, v, 'unplanned'), 3)} | {f(R.arm_means(t, a, v, 'inside'), 3)} "
                             f"| {f(R.arm_means(t, a, v, 'marks'), 3)} | {f(R.mean_cuts(run, a, v))} | {f(R.arm_means(t, a, v, 'gen_s'), 2)} |")
    lines.append("")
    confirmed = {}
    for arm in ARMS:
        for v in voices:
            lines.append(f"S5 {lang} {arm} voice {v}: {'HOLDS' if holds[arm][v] else 'FAILS'}")
        confirmed[arm] = verdict(holds[arm])
        n_slow = sum(h for v, h in holds[arm].items() if not v.startswith(PART2))
        lines.append(f"S5 {lang} {arm}: {'CONFIRMED' if confirmed[arm] else 'NOT CONFIRMED'} (Part 2 speaker "
                     f"{'holds' if any(h for v, h in holds[arm].items() if v.startswith(PART2)) else 'fails'}; {n_slow} of "
                     f"{sum(not v.startswith(PART2) for v in voices)} slow voices hold; needs >= {MIN_SLOW}; "
                     f"F3 {'run' if speaker_rows is not None else 'not run'})")
    lines.append(f"S5 {lang} C1 against B: beats B on {', '.join(wins) if wins else 'no criterion'}"
                 + (" -> confirmed and beats B on no criterion: not wired" if confirmed["C1"] and not wins else
                    " -> confirmed C1 is wired behind an off-by-default flag" if confirmed["C1"] else ""))
    data["confirmed"], data["beats_B_on"] = confirmed, wins
    return "\n".join(lines) + "\n", data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--speaker", type=Path, help="speaker_check export (JSONL: id, similarity)")
    p.add_argument("--lang", default=None)
    a = p.parse_args(argv)
    lang = a.lang or next((x for x in ("hi", "ta") if f"_{x}_" in a.out.parent.name), "?")
    rows = M.read_jsonl(a.speaker) if a.speaker else None
    text, data = report(R.Run(a.out), speaker_rows=rows, lang=lang)
    (a.out / "measures" / "s5_rule.md").write_text(text, encoding="utf-8")
    (a.out / "measures" / "s5_rule.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
