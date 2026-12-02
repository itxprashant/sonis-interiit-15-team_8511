"""Apply the third pilot's written criteria (README: a ceiling a slow voice can keep up with).

    python -m eval.experiments.prosody_research.slow_pilot <run out> [<run out> ...] [--arms B40 B45 Bj Vj]

Per voice and ceiling arm, against the current handoff (A): facts and spelled codes heard, unmarked pauses and pauses
inside a fact per reply (paired, with intervals), and whether each of the three criteria holds. Then the choice rule:
the arms that hold everywhere, the largest mean fall in unmarked pauses, and Vj when it is within 0.25 of the best.
The same criteria judge the held-out test of the chosen arm (``--held-out``: at least two of three voices).
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from eval.experiments.prosody_research import confirm as F

ARMS = ("B40", "B45", "Bj", "Vj")
TIE = 0.25


def codes(rows, arm):
    every = F.SINGLE + F.LONGER
    return F.total(rows, arm, every, F.CODE_KEY), F.total(rows, arm, every, "codes")


def judge(v, arm) -> dict:
    """The three criteria for one voice and one arm: {name: (holds, text)} plus the fall in unmarked pauses."""
    c = v["pooled"].get(f"{arm} - A", {})
    xs, n = F.facts(v["asr"], arm, F.SINGLE)
    as_, _ = F.facts(v["asr"], "A", F.SINGLE)
    xm, nm = F.facts(v["asr"], arm, ("medium",))
    am, _ = F.facts(v["asr"], "A", ("medium",))
    xc, nc = codes(v["asr"], arm)
    ac, _ = codes(v["asr"], "A")
    unmarked, inside = c.get("unmarked_pauses") or {}, c.get("inside_group_pauses") or {}
    facts_ok = xs >= as_ - 2 and xm >= am - 1 and xc >= ac - 1
    return {
        "1 facts and codes": (facts_ok, f"single {xs} against {as_} of {n}; 15–25 s {xm} against {am} of {nm}; codes {xc} against {ac} of {nc}"),
        "2 unmarked pauses": (bool(unmarked.get("n")) and unmarked["hi"] < 0, F.interval(unmarked)),
        "3 pauses inside a fact": (not inside.get("n") or inside["hi"] <= 0, F.interval(inside)),
        "fall": unmarked.get("mean"),
        "rate": F.rate(v["clips"], arm),
    }


def choose(judged, arms, need_all=True) -> tuple[str | None, dict]:
    """(chosen arm or None, {arm: (voices where 1-3 hold, mean change in unmarked pauses)})."""
    voices = sorted(judged)
    score = {}
    for arm in arms:
        ok = [all(judged[v][arm][k][0] for k in list(judged[v][arm])[:3]) for v in voices]
        falls = [judged[v][arm]["fall"] for v in voices if judged[v][arm]["fall"] is not None]
        score[arm] = (sum(ok), statistics.fmean(falls) if falls else None)
    passing = [a for a in arms if score[a][0] == len(voices)] if need_all else [a for a in arms if score[a][0] >= min(2, len(voices))]
    if not passing:
        return None, score
    best = min(passing, key=lambda a: score[a][1])
    if "Vj" in passing and score["Vj"][1] <= score[best][1] + TIE:
        best = "Vj"
    return best, score


def table(judged, voices_info, arms) -> str:
    lines = ["| voice (free rate of A) | arm | syllables/s | 1 facts and codes | 2 unmarked pauses per reply, arm − A | 3 pauses inside a fact, arm − A |",
             "|---|---|---:|---|---|---|"]
    for voice in sorted(judged):
        for arm in arms:
            j = judged[voice][arm]
            cell = lambda k, j=j: f"{j[k][1]}: {F.yes(j[k][0])}"
            lines.append(f"| {voice} ({F.rate(voices_info[voice]['clips'], 'A'):.2f}) | {arm} | {j['rate']:.2f} | {cell('1 facts and codes')} | "
                         f"{cell('2 unmarked pauses')} | {cell('3 pauses inside a fact')} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outs", nargs="+", type=Path)
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--held-out", action="store_true", help="the held-out test: two of three voices are enough")
    p.add_argument("--codes", choices=sorted(F.CODES), default="declared", help="how a spelled code is read in the transcript")
    a = p.parse_args()
    F.CODE_KEY = F.CODES[a.codes]
    voices = F.load(a.outs)
    judged = {voice: {arm: judge(v, arm) for arm in a.arms} for voice, v in voices.items()}
    chosen, score = choose(judged, a.arms, need_all=not a.held_out)
    text = ["# Slow prompts: ceiling arms against the current handoff", "", f"Spelled codes read as: {a.codes}.", "",
            "Runs: " + ", ".join(sorted({f"{v['run']} ({v['job']})" for v in voices.values()})), "", table(judged, voices, a.arms),
            "| arm | voices where 1–3 hold | mean change in unmarked pauses per reply |", "|---|---:|---:|"]
    text += [f"| {arm} | {score[arm][0]} of {len(voices)} | {score[arm][1]:+.3f} |" if score[arm][1] is not None else f"| {arm} | {score[arm][0]} of {len(voices)} | – |"
             for arm in a.arms]
    text += ["", f"**{'Held-out test' if a.held_out else 'Choice'}: {chosen or 'none'}**", "", "**Every arm, voice by voice**", "",
             F.overview(a.outs, ["A"] + list(a.arms) + ["Wj"])]
    out = "\n".join(text)
    print(out)
    return out


if __name__ == "__main__":
    main()
