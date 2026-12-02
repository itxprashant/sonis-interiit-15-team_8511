"""Apply the written rule of the second held-out test of the sixth stage (README: "Held-out test B").

    python -m eval.experiments.prosody_research.grid_confirm <grid_confirm_ta out> <grid_confirm_hi out> [--arm H4]

Run ``measure`` on each run first. One arm, H3 (the plan's silences held in one call, made of the voice's own pause),
against the current handoff (A), on fresh replies in the Part 2 speaker's voice: the question is whether it is worth
having in place of the one call a voice system makes today, not in place of the phrase plan. Six criteria, the first
three and the fifth the ones the plan itself had to pass against A: facts on single replies; unmarked pauses; pauses
inside a fact; more marks with a pause; facts on the longer messages; every phrase spoken. The FLEURS control is judged
by the same six and reported. Beside them, with no rule: the arm against the plan.

``--arm H4``: the second look at the same replies (README), the same six for the short holds; every grid arm of the
run is then in the tables, and H4 is also set against H3.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from eval.experiments.prosody_research import confirm as F
from eval.experiments.prosody_research import design as D  # noqa: F401 - module or torch import kept as it was (side effects)
from eval.experiments.prosody_research import grid_check as K
from eval.experiments.prosody_research import grid_pilot as GP
from eval.experiments.prosody_research import pitch as P
from eval.experiments.prosody_research import slow_pilot as SP
from eval.experiments.prosody_research import summary as S

ARM = "H3"
ARMS = ("S1", "H3", "H4", "H4G30")       # the grid arms of the second look and of the held-out round, in the order of their tables
UNMARKED, INSIDE, SILENT = 0.15, 0.10, 0.01


def judge(d, voice, arm=ARM) -> dict:
    """{criterion: (holds, the figures it rests on)} for one voice."""
    v = d["voices"][voice]
    c = v["pooled"].get(f"{arm} - A", {})
    xs, n = F.facts(v["asr"], arm, F.SINGLE)
    as_, _ = F.facts(v["asr"], "A", F.SINGLE)
    xl, nl = F.facts(v["asr"], arm, F.LONGER)
    al, _ = F.facts(v["asr"], "A", F.LONGER)
    un, inside, marks = (c.get(k) or {} for k in ("unmarked_pauses", "inside_group_pauses", "marked_pause_share"))
    grids = [r for r in d["tokens"] if r["voice"] == voice and r["arm"] == arm and r["phrases"]]
    silent = sum(bool(r["unspoken"]) for r in grids)
    return {"1 facts heard, single replies": (xs >= as_ - 2, f"{xs} against {as_} of {n}"),
            "2 unmarked pauses per reply, arm − A": (bool(un.get("n")) and un["hi"] <= UNMARKED, F.interval(un)),
            "3 pauses inside a fact per reply, arm − A": (not inside.get("n") or inside["hi"] <= INSIDE, F.interval(inside)),
            "4 marks with a pause, arm − A": (bool(marks.get("n")) and marks["lo"] > 0, F.interval(marks)),
            "5 facts heard, 15–25 s messages": (xl >= al, f"{xl} against {al} of {nl}"),
            "6 every phrase spoken": (bool(grids) and silent <= SILENT * len(grids), f"a phrase left silent in {silent} of {len(grids)} clips")}


def against_plan(d, voice, arm) -> tuple[bool, str]:
    """The second reading of the held-out round (README): does the arm hear what the plan hears, with no more unmarked
    pauses? The grid pilot's K1 against the plan, and unmarked pauses per reply, arm − plan, upper end at most +0.15."""
    v, plan = d["voices"][voice], d["plan"]
    xs, n = F.facts(v["asr"], arm, F.SINGLE)
    ps, _ = F.facts(v["asr"], plan, F.SINGLE)
    xl, nl = F.facts(v["asr"], arm, F.LONGER)
    pl, _ = F.facts(v["asr"], plan, F.LONGER)
    al, _ = F.facts(v["asr"], "A", F.LONGER)
    xc, nc = SP.codes(v["asr"], arm)
    pc, _ = SP.codes(v["asr"], plan)
    un = (v["pooled"].get(f"{arm} - {plan}") or {}).get("unmarked_pauses") or {}
    ok = xs >= ps - 2 and xl >= pl - 1 and xl >= al and xc >= pc - 1 and bool(un.get("n")) and un["hi"] <= UNMARKED
    return ok, (f"facts single {xs} against {ps} of {n}; 15–25 s {xl} against {pl} (A {al}) of {nl}; codes {xc} against {pc} of {nc}; "
                f"unmarked pauses per reply, {arm} − {plan} {F.interval(un)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outs", nargs="+", type=Path)
    p.add_argument("--arm", default=ARM, help="the grid arm the six criteria are applied to")
    a = p.parse_args()
    F.CODE_KEY = F.CODES["split"]
    chosen, second = a.arm, a.arm != ARM
    text = [f"# Held silences in one call ({chosen}) against the current handoff, on fresh replies", "",
            "Single replies: repeats averaged within a reply, interval over replies. Codes read with names written together counted.", ""]
    verdict = {}
    for d in map(GP.load, a.outs):
        plan = d["plan"]
        text += [f"**{d['lang']}, run {d['out'].parent.name} ({d['bind'].get('job_id')})**", "",
                 "| voice | " + " | ".join(judge(d, d["part2"], chosen)) + " | all hold |", "|---|" + "---|" * 7]
        for voice in F.order(d["voices"]):
            j = judge(d, voice, chosen)
            ok = all(flag for flag, _ in j.values())
            if voice == d["part2"]:
                verdict[d["lang"]] = ok
            text.append(f"| {voice}{'' if voice == d['part2'] else ' (control, reported)'} | " + " | ".join(f"{t}: {F.yes(f)}" for f, t in j.values())
                        + f" | {'yes' if ok else 'no'} |")
        text += ["", f"**{d['lang']}: {chosen} {'holds' if verdict[d['lang']] else 'does not hold'} as a one-call handoff for the Part 2 speaker.**", ""]
        heard, figures = against_plan(d, d["part2"], chosen)
        text += [f"Against the plan, Part 2 speaker (the second reading): {figures}: **{'hears what the plan hears' if heard else 'does not'}**.", ""]
        pairs = ((chosen, "A"), (chosen, plan)) + (((chosen, ARM), (ARM, "A"), ("S1", "A"), (ARM, "S1"), (chosen, "S1")) if second else ()) + ((plan, "A"),)
        for voice in F.order(d["voices"]):
            v = d["voices"][voice]
            text += [f"*{voice}*", "",
                     ("| arm | facts heard: single | 15–25 s | codes exact | marks with a pause | silence at a mark, median (ms) | unmarked pauses per reply | "
                     "pauses inside a fact | syllables/s | generation: single / 15–25 s (s) | first audio: single / 15–25 s (s) |"),
                     "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for arm in ("A", plan) + (ARMS if second else (ARM,)):
                one, mid = (S.arm_row(d["clips"], d["asr"], d["bounds"], voice, arm, kinds) for kinds in (F.SINGLE, ("medium",)))
                if not one:
                    continue
                xs, n = F.facts(v["asr"], arm, F.SINGLE)
                xl, nl = F.facts(v["asr"], arm, F.LONGER)
                xc, nc = SP.codes(v["asr"], arm)
                text.append(f"| {arm} | {xs}/{n} | {xl}/{nl} | {xc}/{nc} | {S.cell(*one['marked'])} | {one['marked_gap_ms']} | {one['unmarked'][0] / one['n']:.2f} | "
                            f"{one['inside'][0]}/{one['inside'][1]} | {one['articulation']:.2f} | {one['latency']:.2f} / {mid['latency'] if mid else float('nan'):.2f} | "
                            f"{one['first']:.2f} / {mid['first'] if mid else float('nan'):.2f} |")
            found = d["pitch"][voice]
            text += ["", ("| contrast | marks with a pause | unmarked pauses per reply | silence at a mark (s) | seconds of a reply | "
                     "rise in pitch after a comma (st) | level step across it, size (dB) |"), "|---|---|---|---|---|---|---|"]
            for arm, base in pairs:
                c = v["pooled"].get(f"{arm} - {base}")
                if not c:
                    continue
                pc = P.compare(found, base, arm)
                text.append(f"| {arm} − {base} | {F.interval(c.get('marked_pause_share'))} | {F.interval(c.get('unmarked_pauses'))} | "
                            f"{F.interval(c.get('marked_gap'))} | {F.interval(c.get('seconds'))} | {F.interval(pc['reset'])} | {F.interval(pc['step_size'])} |")
            text.append("")
        placed = [r for r in d["placed"] if r["arm"] == chosen]
        inside = [r for r in placed if r["inside_fact"]]
        text += ["Where the held silences fall:", ""] + K.placement_table(placed) + [
            "", f"Held silences inside a fact: {len(inside)}" + (": " + "; ".join(f"`{r['id']}`" for r in inside[:10]) if inside else "") + ".", ""]
    text.append("**" + "; ".join(f"{lang}: {'holds' if ok else 'does not hold'}" for lang, ok in sorted(verdict.items())) + ".**")
    print("\n".join(text))


if __name__ == "__main__":
    main()
