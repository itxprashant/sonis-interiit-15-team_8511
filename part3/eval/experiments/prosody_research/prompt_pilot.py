"""Apply the fourth pilot's written criteria (README: the prompt itself).

    python -m eval.experiments.prosody_research.prompt_pilot <run out> [<run out> ...]
    python -m eval.experiments.prosody_research.prompt_pilot --held-out tight <run out> [...]     # the test of a carried arm
    python -m eval.experiments.prosody_research.prompt_pilot --relation <run out with edited prompts> <run out> [...]

Two candidates against the current handoff (A), voice by voice: the plan a language carries under the prompt with its
pauses cut short (``tight``: Pt in Tamil, Ft in Hindi) and the plan with a ceiling at 0.9 of the voice's own rate
(``V9``). A slow voice is asked for three things against A; a control voice only for no harm beyond the carried
plan's own record (against that plan under the served prompt). Then the choice rule, and the prompt-only contrasts the
choice does not use (At - A, At - Am, the plan under either prompt).
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from eval.experiments.prosody_research import confirm as F
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import slow_pilot as SP
from eval.experiments.prosody_research import summary as S

CONTROLS = ("fleurs", F.PART2)             # voices asked only for no harm
NO_HARM, TIE = 0.10, 0.25
CANDIDATES = ("tight", "V9")


def lang_of(voice: str) -> str:
    return voice.rsplit("_", 1)[-1]


def arm_of(candidate: str, voice: str) -> str:
    """The arm a candidate is in a voice's language: the carried plan under the tightened prompt, or V9."""
    return D.CARRIED[lang_of(voice)][0] + "t" if candidate == "tight" else candidate


def is_control(voice: str) -> bool:
    return voice.startswith(CONTROLS)


def share(pair) -> float:
    return pair[0] / pair[1] if pair and pair[1] else 0.0


def base_of(candidate: str, voice: str) -> str:
    """The arm a candidate is compared with: the current handoff in a slow voice; in a control the carried plan under
    the prompt as served (README: amendment to the control check)."""
    return D.CARRIED[lang_of(voice)] if is_control(voice) else "A"


def judge(v, rows, arm, control, base="A") -> dict:
    """The criteria for one voice and one arm against ``base``: {name: (holds, text)} and the change in unmarked pauses
    per reply. ``rows``: {arm: summary.arm_row} of single replies (the places inside a fact with a pause)."""
    c = v["pooled"].get(f"{arm} - {base}", {})
    xs, n = F.facts(v["asr"], arm, F.SINGLE)
    as_, _ = F.facts(v["asr"], base, F.SINGLE)
    xm, nm = F.facts(v["asr"], arm, ("medium",))
    am, _ = F.facts(v["asr"], base, ("medium",))
    xc, nc = SP.codes(v["asr"], arm)
    ac, _ = SP.codes(v["asr"], base)
    unmarked, inside = c.get("unmarked_pauses") or {}, c.get("inside_group_pauses") or {}
    out = {"1 facts and codes": (xs >= as_ - 2 and xm >= am - 1 and xc >= ac - 1,
                                 f"single {xs} against {as_} of {n}; 15–25 s {xm} against {am} of {nm}; codes {xc} against {ac} of {nc}")}
    if control:
        out["2 unmarked pauses, no harm"] = (bool(unmarked.get("n")) and unmarked["hi"] <= NO_HARM, F.interval(unmarked))
    else:
        mine, theirs = rows[arm]["inside"], rows[base]["inside"]
        out["2 unmarked pauses"] = (bool(unmarked.get("n")) and unmarked["hi"] < 0, F.interval(unmarked))
        out["3 pauses inside a fact"] = (share(mine) <= share(theirs) + 1e-12,
                                         f"{mine[0]}/{mine[1]} against {theirs[0]}/{theirs[1]} places; per reply {F.interval(inside)}")
    out["fall"] = unmarked.get("mean")
    return out


def holds(j) -> bool:
    return all(flag for name, (flag, _) in ((k, v) for k, v in j.items() if k != "fall"))


def choose(judged) -> tuple[str | None, dict]:
    """(carried candidate or None, {candidate: (slow voices where it holds, controls where it does no harm, mean change
    in unmarked pauses per reply over the slow voices)}). ``judged``: {voice: {candidate: judge(...)}}."""
    slow = [v for v in sorted(judged) if not is_control(v)]
    controls = [v for v in sorted(judged) if is_control(v)]
    score = {}
    for cand in CANDIDATES:
        falls = [judged[v][cand]["fall"] for v in slow if judged[v][cand]["fall"] is not None]
        score[cand] = (sum(holds(judged[v][cand]) for v in slow), sum(holds(judged[v][cand]) for v in controls),
                       statistics.fmean(falls) if falls else None)
    passing = [c for c in CANDIDATES if score[c][0] == len(slow) and score[c][1] == len(controls) and slow]
    if not passing:
        return None, score
    best = min(passing, key=lambda c: score[c][2])
    if "tight" in passing and score["tight"][2] <= score[best][2] + TIE:
        best = "tight"
    return best, score


def held_out(judged, candidate) -> tuple[bool, dict]:
    """(holds for slow prompts, {language: slow voices where 1-3 hold}): at least two of three in each language."""
    by = {}
    for voice in sorted(judged):
        if not is_control(voice):
            by.setdefault(lang_of(voice), []).append(holds(judged[voice][candidate]))
    return bool(by) and all(sum(v) >= min(2, len(v)) for v in by.values()), {k: f"{sum(v)} of {len(v)}" for k, v in by.items()}


def criteria_table(judged, rates) -> str:
    lines = ["| voice (its own rate) | candidate: arm against its base | 1 facts and codes | 2 unmarked pauses per reply, arm − base | 3 pauses inside a fact |",
             "|---|---|---|---|---|"]
    for voice in sorted(judged, key=lambda v: (is_control(v), v)):
        for cand in judged[voice]:
            j = judged[voice][cand]
            names = [k for k in j if k != "fall"]
            cells = [f"{j[k][1]}: {F.yes(j[k][0])}" for k in names] + ["not asked of a control"] * (3 - len(names))
            lines.append(f"| {voice}{' (control)' if is_control(voice) else ''} ({rates[voice]:.2f}) | {cand}: {arm_of(cand, voice)} against "
                         f"{base_of(cand, voice)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def mechanism_table(voices) -> str:
    """The prompt-only contrasts: one call under either prompt, the same seconds without the prompt change, the plan
    under either prompt."""
    lines = ["| voice | contrast | unmarked pauses per reply | pauses inside a fact per reply | share of marks with a pause | syllables/s between pauses | seconds |",
             "|---|---|---|---|---|---|---|"]
    for voice in sorted(voices, key=lambda v: (is_control(v), v)):
        plan = D.CARRIED[lang_of(voice)]
        for pair in ("At - A", "Am - A", "At - Am", f"{plan[0]}t - {plan}", f"{plan[0]}t - At", f"{plan[0]}t - V9"):
            c = voices[voice]["pooled"].get(pair)
            if not c:
                continue
            lines.append(f"| {voice} | {pair} | " + " | ".join(F.interval(c.get(k)) for k in (
                "unmarked_pauses", "inside_group_pauses", "marked_pause_share", "articulation_rate", "seconds")) + " |")
    return "\n".join(lines) + "\n"


def prompts_table(outs) -> str:
    """What the tightening took out of each prompt (bind.json of each run)."""
    import json
    lines = ["| prompt | seconds per unit of weight: as served → tightened | cuts | seconds removed | pauses of 150 ms or more left after the generator's own trimming: as served → tightened |",
             "|---|---|---:|---:|---|"]
    seen = set()
    for out in map(Path, outs):
        for key, v in sorted(json.loads((out / "bind.json").read_text(encoding="utf-8"))["voices"].items()):
            if v.get("edit") and key not in seen:
                seen.add(key)
                a, b = v["pauses_as_served"], v["pauses_edited"]
                lines.append(f"| {v['of']} | {v['served_seconds_per_weight']:.4f} → {v['seconds_per_weight']:.4f} | {v['cuts']} | {v['removed_seconds']:.2f} | "
                             f"{a['pauses']} ({a['pause_seconds']:.2f} s) → {b['pauses']} ({b['pause_seconds']:.2f} s) |")
    return "\n".join(lines) + "\n"


def relation(prompt_out, outs) -> str:
    """Across voices: the pauses in a prompt (``bind.json`` of a run that edited it) against the unmarked pauses of its
    replies under the current handoff (arm A, single replies, in whichever of ``outs`` holds the voice). An observation
    over a handful of prompts, some on different replies; the pilot is the test."""
    import json
    bind = json.loads((Path(prompt_out) / "bind.json").read_text(encoding="utf-8"))["voices"]
    rows = []
    for out in map(Path, outs):
        clips, asr, bounds, _ = S.load(out)
        for voice in sorted({c["voice"] for c in clips}):
            a, edited = S.arm_row(clips, asr, bounds, voice, "A", F.SINGLE), bind.get(D.prompt_key(voice, D.TIGHT))
            if a and edited:
                p = edited["pauses_as_served"]
                rows.append((lang_of(voice), p["pauses"] / p["seconds"], voice, p, a, out.parent.name))
    lines = ["| language | prompt | pauses in the prompt | per second of prompt | unmarked pauses per short reply, current handoff | places inside a fact with a pause | replies from |",
             "|---|---|---|---:|---:|---:|---|"]
    for lang, per_s, voice, p, a, run in sorted(rows, key=lambda r: (r[0], -r[1])):
        lines.append(f"| {lang} | {voice} | {p['pauses']} ({p['pause_seconds']:.2f} s of {p['seconds']:.1f} s) | {per_s:.2f} | {a['unmarked'][0] / a['n']:.2f} | "
                     f"{a['inside'][0]}/{a['inside'][1]} | {run} |")
    return "\n".join(lines) + "\n"


def describe(outs, arms) -> str:
    """The three criteria for any arms against A, voice by voice, with no rule applied (arms that were not candidates)."""
    voices = F.load(outs)
    lines = ["| voice (its own rate) | arm against A | 1 facts and codes | 2 unmarked pauses per reply, arm − A | 3 pauses inside a fact |", "|---|---|---|---|---|"]
    for out in outs:
        clips, asr, bounds, _ = S.load(out)
        for voice in sorted({c["voice"] for c in clips}):
            rows = {arm: S.arm_row(clips, asr, bounds, voice, arm, F.SINGLE) for arm in sorted({c["arm"] for c in clips if c["voice"] == voice})}
            for arm in arms:
                if arm in rows and "A" in rows:
                    j = judge(voices[voice], rows, arm, control=False)
                    lines.append(f"| {voice} ({F.rate(voices[voice]['clips'], 'A'):.2f}) | {arm} | " + " | ".join(f"{j[k][1]}: {F.yes(j[k][0])}" for k in j if k != "fall") + " |")
    return "\n".join(lines) + "\n\n" + F.overview(outs, ["A"] + list(arms))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outs", nargs="+", type=Path)
    p.add_argument("--held-out", choices=CANDIDATES, help="judge this carried candidate by the held-out rule")
    p.add_argument("--relation", type=Path, help="only print prompt pauses against reply pauses; the run whose bind.json holds the edited prompts")
    p.add_argument("--describe", nargs="+", metavar="ARM", help="only print the three criteria for these arms against A (no rule is applied)")
    p.add_argument("--codes", choices=sorted(F.CODES), default="declared", help="how a spelled code is read in the transcript")
    a = p.parse_args()
    F.CODE_KEY = F.CODES[a.codes]
    if a.relation:
        print(relation(a.relation, a.outs))
        return
    if a.describe:
        print(describe(a.outs, a.describe))
        return
    voices = F.load(a.outs)
    rows = {}
    for out in a.outs:
        clips, asr, bounds, _ = S.load(out)
        for voice in sorted({c["voice"] for c in clips}):
            rows[voice] = {arm: S.arm_row(clips, asr, bounds, voice, arm, F.SINGLE) for arm in sorted({c["arm"] for c in clips if c["voice"] == voice})}
    cands = (a.held_out,) if a.held_out else CANDIDATES
    judged = {voice: {c: judge(v, rows[voice], arm_of(c, voice), is_control(voice), base_of(c, voice)) for c in cands}
              for voice, v in voices.items() if all(arm_of(c, voice) in rows[voice] and base_of(c, voice) in rows[voice] for c in cands)}
    rates = {voice: F.rate(v["clips"], "A") for voice, v in voices.items()}
    voices = {voice: v for voice, v in voices.items() if voice in judged}             # a voice with only some arms (a smoke run) is left out
    text = ["# The prompt itself: candidates against the current handoff", "", f"Spelled codes read as: {a.codes}.", "",
            "Runs: " + ", ".join(sorted({f"{v['run']} ({v['job']})" for v in voices.values()})), "", prompts_table(a.outs), criteria_table(judged, rates)]
    if a.held_out:
        ok, by = held_out(judged, a.held_out)
        text += [f"Slow voices where 1–3 hold: {by}", "", f"**Held-out test of {a.held_out}: {'holds for slow prompts' if ok else 'does not hold'}**", ""]
    else:
        chosen, score = choose(judged)
        text += ["| candidate | slow voices where 1–3 hold | controls with no harm | mean change in unmarked pauses per reply, slow voices |", "|---|---:|---:|---:|"]
        text += [f"| {c} | {score[c][0]} | {score[c][1]} | {score[c][2]:+.3f} |" if score[c][2] is not None else f"| {c} | {score[c][0]} | {score[c][1]} | – |"
                 for c in CANDIDATES]
        text += ["", f"**Choice: {chosen or 'none'}**", ""]
    arms = ["A", "At", "Am", "Pj", "Pt", "Fj", "Ft", "V9", "N9"]
    text += ["**The prompt-only contrasts (single replies, repeats averaged within a reply)**", "", mechanism_table(voices),
             "**Every arm, voice by voice**", "", F.overview(a.outs, arms)]
    out = "\n".join(text)
    print(out)
    return out


if __name__ == "__main__":
    main()
