"""Apply the sixth stage's pilot rules (README: "Step 2: the pilot").

    python -m eval.experiments.prosody_research.grid_pilot <grid_ta out> <grid_hi out>
    python -m eval.experiments.prosody_research.grid_pilot --candidates H6 <grid_ta b out> <grid_hi b out>      # the supplement

Run ``measure`` on each run first. Four candidates, each against the plan its language carries (P) and the current
handoff (A) in the Part 2 speaker's voice, and for no harm in the FLEURS control:

    H3, H4   one call, the plan's silences held in the grid (made of the voice's own pause; full and short holds)
    L0, L3   one call per phrase with everything generated so far held (no hold; short own-pause holds)

K1 what the plan gains is kept (facts, codes); K2 the marks get their pause; K3 no new pauses; K4 every phrase is
spoken; K5 (left context only) the pitch rises less after a comma than under the plan. Then what is carried, and
what the rule does not use. Codes are read with names written together counted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.experiments.prosody_research import confirm as F
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import grid_check as K
from eval.experiments.prosody_research import pitch as P
from eval.experiments.prosody_research import slow_pilot as SP
from eval.experiments.prosody_research import summary as S
from eval.experiments.prosody_research.measure import Run

ONE, LEFT = ("H3", "H4"), ("L0", "L3")              # the pilot's candidates; ``--candidates`` names another table's
ONE_CALL, PHRASE_BY_PHRASE = ("H3", "H4", "H6"), ("L0", "L3")
CANDIDATES = ONE + LEFT
TIE = {"H4": 0, "L0": 0}                              # README: which arm of a kind goes on when both pass and hear the same facts
UNMARKED, INSIDE, SILENT = 0.15, 0.10, 0.01


def lang_of(voice: str) -> str:
    return voice.rsplit("_", 1)[-1]


def load(out, lang=None) -> dict:
    """Everything the rules read from one run. ``lang``: only the voices of one language (a smoke run holds both)."""
    out = Path(out)
    run = Run(out)
    clips, asr, bounds, bind = S.load(out)
    voices = {name: v for name, v in F.load([out]).items() if lang in (None, lang_of(name))}
    part2 = next(v for v in voices if v.startswith(F.PART2))
    lang = lang_of(part2)
    plan = D.CARRIED[lang]
    arms = [a for a in ("A", plan, "S1") + ONE_CALL + PHRASE_BY_PHRASE if any(c["arm"] == a for c in clips)]
    return {"out": out, "run": run, "clips": clips, "asr": asr, "bounds": bounds, "bind": bind, "voices": voices, "lang": lang, "plan": plan, "part2": part2, "arms": arms,
                "tokens": K.token_rows(run), "placed": [r for r in K.placement_rows(run) if r["voice"] in voices],
                "pitch": {voice: P.rows(run, voice, arms, cut_arm=plan) for voice in voices}}


def facts_of(v, arm) -> tuple[int, int, int, int]:
    xs, n = F.facts(v["asr"], arm, F.SINGLE)
    xm, nm = F.facts(v["asr"], arm, ("medium",))
    return xs, n, xm, nm


def judge(d, voice, arm) -> dict:
    """{criterion: (holds, the figures it rests on)} for one candidate in one voice."""
    v, plan = d["voices"][voice], d["plan"]
    against_a, against_p = v["pooled"].get(f"{arm} - A", {}), v["pooled"].get(f"{arm} - {plan}", {})
    xs, n, xm, nm = facts_of(v, arm)
    ps, _, pm, _ = facts_of(v, plan)
    _, _, am, _ = facts_of(v, "A")
    xc, nc = SP.codes(v["asr"], arm)
    pc, _ = SP.codes(v["asr"], plan)
    text = f"single {xs} against {ps} of {n}; 15–25 s {xm} against {pm} (A {am}) of {nm}; codes {xc} against {pc} of {nc}"
    kept = xs >= ps - 2 and xm >= pm - 1 and xc >= pc - 1
    if not voice.startswith(F.PART2):                              # the control: no harm against the plan
        u = against_p.get("unmarked_pauses") or {}
        return {"K1 facts and codes, against the plan": (kept, text),
                "unmarked pauses per reply, arm − plan": (bool(u.get("n")) and u["hi"] <= UNMARKED, F.interval(u))}
    marks, un, inside = (against_a.get(k) or {} for k in ("marked_pause_share", "unmarked_pauses", "inside_group_pauses"))
    grids = [r for r in d["tokens"] if r["voice"] == voice and r["arm"] == arm and r["phrases"]]
    silent = sum(bool(r["unspoken"]) for r in grids)
    out = {"K1 facts and codes": (kept and xm >= am, text),
           "K2 marks with a pause, arm − A": (bool(marks.get("n")) and marks["lo"] > 0, F.interval(marks)),
           "K3 no new pauses, arm − A": (bool(un.get("n")) and un["hi"] <= UNMARKED and (not inside.get("n") or inside["hi"] <= INSIDE),
                                         f"unmarked {F.interval(un)}; inside a fact {F.interval(inside)}"),
           "K4 every phrase spoken": (bool(grids) and silent <= SILENT * len(grids), f"a phrase left silent in {silent} of {len(grids)} clips")}
    if arm in PHRASE_BY_PHRASE:
        reset = P.compare(d["pitch"][voice], plan, arm)["reset"]
        out["K5 rise in pitch after a comma, arm − plan (st)"] = (bool(reset.get("n")) and reset["hi"] < 0, f"{F.interval(reset)} ({reset.get('marks', 0)} marks)")
    return out


def holds(j) -> bool:
    return all(flag for flag, _ in j.values())


def carried(judged, facts) -> dict:
    """{kind: (arm or None, [arms that pass everywhere])}. ``judged``: {language: {voice: {arm: judge(...)}}};
    ``facts``: {arm: facts heard over all development replies of both languages in the Part 2 speaker's voice}."""
    out = {}
    for kind in (ONE, LEFT):
        passing = [a for a in kind if all(holds(by[a]) for voices in judged.values() for by in voices.values())]
        if len(passing) > 1 and len({facts[a] for a in passing}) > 1:
            pick = max(passing, key=lambda a: facts[a])
        else:
            pick = next((a for a in passing if a in TIE), passing[0]) if passing else None
        out[kind] = (pick, passing)
    return out


def criteria_table(d, judged) -> str:
    lines = [f"**{d['lang']}: candidates against the plan ({d['plan']}) and the current handoff, run {d['out'].parent.name} ({d['bind'].get('job_id')})**", ""]
    for voice in F.order(d["voices"]):
        wide = max((list(j) for j in judged[voice].values()), key=len)
        lines += [f"*{voice}{'' if voice.startswith(F.PART2) else ' (control: no harm against the plan)'}*", "",
                  "| arm | " + " | ".join(wide) + " | all hold |", "|---|" + "---|" * (len(wide) + 1)]
        for arm in CANDIDATES:
            j = judged[voice][arm]
            cells = [f"{j[k][1]}: {F.yes(j[k][0])}" if k in j else "not asked" for k in wide]
            lines.append(f"| {arm} | " + " | ".join(cells) + f" | {'yes' if holds(j) else 'no'} |")
        lines.append("")
    return "\n".join(lines)


def reported(d) -> str:
    """What the rule does not use: the same grid with and without its holds, cost, pitch and level at the plan's cuts."""
    voice, plan, v = d["part2"], d["plan"], d["voices"][d["part2"]]
    lines = [f"**{d['lang']}, {voice}: reported, no rule**", "",
             ("| arm | facts heard: single | 15–25 s | codes exact | marks with a pause | silence at a mark, median (ms) | unmarked pauses per reply | "
             "pauses inside a fact | syllables/s | generation: single / 15–25 s (s) | first audio: single / 15–25 s (s) | a phrase left silent, clips |"),
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in d["arms"]:
        one, mid = (S.arm_row(d["clips"], d["asr"], d["bounds"], voice, arm, kinds) for kinds in (F.SINGLE, ("medium",)))
        if not one:
            continue
        xs, n, xm, nm = facts_of(v, arm)
        xc, nc = SP.codes(v["asr"], arm)
        grids = [r for r in d["tokens"] if r["voice"] == voice and r["arm"] == arm and r["phrases"]]
        lines.append(f"| {arm} | {xs}/{n} | {xm}/{nm} | {xc}/{nc} | {S.cell(*one['marked'])} | {one['marked_gap_ms']} | {one['unmarked'][0] / one['n']:.2f} | "
                     f"{one['inside'][0]}/{one['inside'][1]} | {one['articulation']:.2f} | {one['latency']:.2f} / {mid['latency'] if mid else float('nan'):.2f} | "
                     f"{one['first']:.2f} / {mid['first'] if mid else float('nan'):.2f} | "
                     + (f"{sum(bool(r['unspoken']) for r in grids)} of {len(grids)}" if grids else "–") + " |")
    lines += ["", "| contrast (single replies) | marks with a pause | unmarked pauses per reply | pauses inside a fact per reply | syllables/s | seconds |", "|---|---|---|---|---|---|"]
    for arm in [x for x in d["arms"] if x not in ("A", plan, "S1")]:
        for base in ("S1", "H3", plan):
            c = v["pooled"].get(f"{arm} - {base}")
            if c:
                lines.append(f"| {arm} − {base} | " + " | ".join(F.interval(c.get(k)) for k in (
                    "marked_pause_share", "unmarked_pauses", "inside_group_pauses", "articulation_rate", "seconds")) + " |")
    inside = [r for r in d["placed"] if r["inside_fact"]]
    lines += ["", "Where the held silences fall among the words (fully aligned clips, all lengths):", ""] + K.placement_table(d["placed"]) + [
        "", f"Held silences inside a fact: {len(inside)}" + (": " + "; ".join(
            f"`{r['id']}` (between `{r['between'][0]}` and `{r['between'][1]}`)" for r in inside[:12]) + (" …" if len(inside) > 12 else "") if inside else "") + "."]
    found = d["pitch"][voice]
    lines += ["", f"Pitch and level at the comma-class cuts of the plan ({len({(r['case'], r['boundary'], r['rep']) for r in found})} cuts over the seeds):", "",
              P.table(found, d["arms"]),
              "| contrast | pitch before the comma (st) | rise after it (st) | level step across it (dB) | size of the step (dB) |", "|---|---|---|---|---|"]
    for arm in [a for a in d["arms"] if a not in ("A", plan)]:
        for base in (plan, "A"):
            c = P.compare(found, base, arm)
            lines.append(f"| {arm} − {base} | " + " | ".join(F.interval(c[k]) for k in ("before", "reset", "step", "step_size")) + " |")
    c = P.compare(found, "A", plan)
    lines.append(f"| {plan} − A | " + " | ".join(F.interval(c[k]) for k in ("before", "reset", "step", "step_size")) + " |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outs", nargs="+", type=Path)
    p.add_argument("--lang", nargs="*", help="one language per run, in order: for a run that holds both (a smoke run given twice)")
    p.add_argument("--candidates", nargs="+", help="the arms judged (default: the pilot's four)")
    a = p.parse_args()
    global ONE, LEFT, CANDIDATES
    if a.candidates:
        ONE, LEFT = tuple(x for x in a.candidates if x in ONE_CALL), tuple(x for x in a.candidates if x in PHRASE_BY_PHRASE)
        CANDIDATES = ONE + LEFT
    F.CODE_KEY = F.CODES["split"]
    runs = [load(out, lang) for out, lang in zip(a.outs, a.lang or [None] * len(a.outs))]
    judged = {d["lang"]: {voice: {arm: judge(d, voice, arm) for arm in CANDIDATES} for voice in d["voices"]} for d in runs}
    facts = {arm: sum(sum(facts_of(d["voices"][d["part2"]], arm)[0::2]) for d in runs) for arm in CANDIDATES}
    choice = carried(judged, facts)
    text = ["# The grid pilot: candidates against the plan and the current handoff", "",
            "Spelled codes read with names written together counted. Single replies: repeats averaged within a reply, interval over replies.", ""]
    for d in runs:
        text.append(criteria_table(d, judged[d["lang"]]))
        own = d["out"] / "own_pause.json"
        if own.exists():
            made = json.loads(own.read_text(encoding="utf-8"))
            text += ["The voice's own pause: " + "; ".join(
                f"`{k}`: {v['frames'][1] - v['frames'][0]} frames of `{v['id']}`"
                f"{'' if v.get('trimmed', True) else ' (its longest silence whole: none of five frames)'}" for k, v in sorted(made.items())) + ".", ""]
    text += ["Facts heard over all development replies of both languages, Part 2 speaker: " + ", ".join(f"{a} {facts[a]}" for a in CANDIDATES) + ".", ""]
    for kind, name in ((ONE, "One call"), (LEFT, "Left context")):
        if not kind:
            continue
        pick, passing = choice[kind]
        text.append(f"**{name}: pass in both languages and both controls: {', '.join(passing) or 'none'}. Carried: {pick or 'nothing'}.**")
    text.append("")
    for d in runs:
        text.append(reported(d))
    text += ["**Every arm, voice by voice**", "", F.overview([d["out"] for d in runs], ["A", "Pj", "Fj", "S1"] + list(ONE_CALL + PHRASE_BY_PHRASE))]
    print("\n".join(text))


if __name__ == "__main__":
    main()
