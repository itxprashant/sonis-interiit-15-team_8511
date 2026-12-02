"""Apply the slow-prompt step's written rule (sixth stage, step 4 as written again: README).

    python -m eval.experiments.prosody_research.grid_slow <gridslow_ta out> <gridslow_hi out>
    python -m eval.experiments.prosody_research.grid_slow <gridslow_confirm_ta out> <gridslow_confirm_hi out> --held-out

Run ``measure`` on each run first. One candidate per language, in the slow development prompt: Ht, the plan's silences
held in one call under the prompt with its pauses cut short. Five criteria: facts and codes against the current
handoff (A); fewer unmarked pauses than A; no larger share of places inside a fact with a pause than A; more marks
with a pause than the same prompt in one call with nothing held (At); every phrase spoken. Then what is carried,
language by language, and what the rule does not use (Ht against the plan under the same prompt; H3 against A).
``--held-out``: the same five in each of a language's held-out slow voices; Ht holds for slow prompts in a language
when they hold in at least two of its three voices.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from eval.experiments.prosody_research import confirm as F
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import grid_check as K
from eval.experiments.prosody_research import prompt_pilot as PP
from eval.experiments.prosody_research import slow_pilot as SP
from eval.experiments.prosody_research import summary as S
from eval.experiments.prosody_research.measure import Run

SILENT = 0.01


def load(out) -> list[dict]:
    """One dict per voice of a run."""
    out = Path(out)
    run = Run(out)
    clips, asr, bounds, bind = S.load(out)
    voices = F.load([out])
    tokens, placed = K.token_rows(run), K.placement_rows(run)
    made = []
    for voice in sorted(voices):
        lang = PP.lang_of(voice)
        arms = [a for a in ("A", "At", D.CARRIED[lang][0] + "t", "H3", "Ht") if any(c["arm"] == a and c["voice"] == voice for c in clips)]
        made.append({"out": out, "run": run, "clips": clips, "asr": asr, "bounds": bounds, "bind": bind, "v": voices[voice], "voice": voice, "lang": lang, "arms": arms,
                         "rows": {a: S.arm_row(clips, asr, bounds, voice, a, F.SINGLE) for a in arms},
                         "tokens": [r for r in tokens if r["voice"] == voice], "placed": [r for r in placed if r["voice"] == voice]})
    return made


def judge(d, arm="Ht") -> dict:
    """{criterion: (holds, the figures it rests on)}."""
    v, rows = d["v"], d["rows"]
    xs, n = F.facts(v["asr"], arm, F.SINGLE)
    as_, _ = F.facts(v["asr"], "A", F.SINGLE)
    xc, nc = SP.codes(v["asr"], arm)
    ac, _ = SP.codes(v["asr"], "A")
    against_a, against_t = v["pooled"].get(f"{arm} - A", {}), v["pooled"].get(f"{arm} - At", {})
    un, marks = against_a.get("unmarked_pauses") or {}, against_t.get("marked_pause_share") or {}
    mine, theirs = rows[arm]["inside"], rows["A"]["inside"]
    grids = [r for r in d["tokens"] if r["arm"] == arm and r["phrases"]]
    silent = sum(bool(r["unspoken"]) for r in grids)
    return {"1 facts and codes, against A": (xs >= as_ - 2 and xc >= ac - 1, f"facts {xs} against {as_} of {n}; codes {xc} against {ac} of {nc}"),
            "2 unmarked pauses per reply, arm − A": (bool(un.get("n")) and un["hi"] < 0, F.interval(un)),
            "3 places inside a fact with a pause": (PP.share(mine) <= PP.share(theirs) + 1e-12, f"{mine[0]}/{mine[1]} against {theirs[0]}/{theirs[1]}"),
            "4 marks with a pause, arm − At": (bool(marks.get("n")) and marks["lo"] > 0, F.interval(marks)),
            "5 every phrase spoken": (bool(grids) and silent <= SILENT * len(grids), f"a phrase left silent in {silent} of {len(grids)} clips")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outs", nargs="+", type=Path)
    p.add_argument("--held-out", action="store_true", help="the held-out rule: at least two of a language's three voices")
    a = p.parse_args()
    F.CODE_KEY = F.CODES["split"]
    text = ["# A slow prompt with its pauses cut short and held silences in one call", "",
            "Single replies, three seeds; codes read with names written together counted.", ""]
    passed = {}
    for d in (d for out in a.outs for d in load(out)):
        passed.setdefault(d["lang"], []).append(all(flag for flag, _ in judge(d).values()))
        plan = D.CARRIED[d["lang"]][0] + "t"
        text += [f"**{d['lang']}, {d['voice']}, run {d['out'].parent.name} ({d['bind'].get('job_id')})**", "",
                 "| arm | " + " | ".join(judge(d)) + " | all hold |", "|---|" + "---|" * 6]
        for arm in ("Ht", "H3", "At", plan):                       # the candidate first; the others by the same five, with no rule
            if arm in d["rows"] and d["rows"][arm]:
                j = judge(d, arm)
                ok = all(flag for flag, _ in j.values())
                text.append(f"| {arm}{'' if arm == 'Ht' else ' (not a candidate)'} | " + " | ".join(f"{t}: {F.yes(f)}" for f, t in j.values()) + f" | {'yes' if ok else 'no'} |")
        j = judge(d)
        holds = all(f for f, _ in j.values())
        text += ["", f"**Ht, {d['voice']}: {('1 to 5 hold' if holds else '1 to 5 do not all hold') if a.held_out else ('carried to a held-out test' if holds else 'not carried')}.**", "",
                 ("| arm | facts heard | codes exact | marks with a pause | silence at a mark, median (ms) | unmarked pauses per reply | places inside a fact with a pause | "
                 "syllables/s | seconds of a reply | seconds to generate | a phrase left silent, clips |"), "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm in d["arms"]:
            r = d["rows"][arm]
            if not r:
                continue
            xs, n = F.facts(d["v"]["asr"], arm, F.SINGLE)
            xc, nc = SP.codes(d["v"]["asr"], arm)
            grids = [x for x in d["tokens"] if x["arm"] == arm and x["phrases"]]
            text.append(f"| {arm} | {xs}/{n} | {xc}/{nc} | {S.cell(*r['marked'])} | {r['marked_gap_ms']} | {r['unmarked'][0] / r['n']:.2f} | "
                        f"{r['inside'][0]}/{r['inside'][1]} | {r['articulation']:.2f} | {r['seconds']:.1f} | {r['latency']:.2f} | "
                        + (f"{sum(bool(x['unspoken']) for x in grids)} of {len(grids)}" if grids else "–") + " |")
        text += ["", "| contrast | marks with a pause | unmarked pauses per reply | pauses inside a fact per reply | syllables/s | seconds |", "|---|---|---|---|---|---|"]
        for pair in (f"Ht - {plan}", "Ht - At", "Ht - H3", "Ht - A", "H3 - A", f"{plan} - A", "At - A"):
            c = d["v"]["pooled"].get(pair)
            if c:
                text.append(f"| {pair.replace(' - ', ' − ')} | " + " | ".join(F.interval(c.get(k)) for k in (
                    "marked_pause_share", "unmarked_pauses", "inside_group_pauses", "articulation_rate", "seconds")) + " |")
        inside = [r for r in d["placed"] if r["inside_fact"]]
        text += ["", "Where the held silences fall:", ""] + K.placement_table(d["placed"]) + [
            "", f"Held silences inside a fact: {len(inside)}" + (": " + "; ".join(f"`{r['id']}`" for r in inside[:10]) if inside else "") + ".", ""]
    if a.held_out:
        text += ["**Held-out rule (1 to 5 in at least two of a language's three held-out slow voices):** " + "; ".join(
            f"{lang}: {sum(v)} of {len(v)} voices, Ht {'holds' if sum(v) >= min(2, len(v)) else 'does not hold'} for slow prompts" for lang, v in sorted(passed.items())) + ".", ""]
    print("\n".join(text))


if __name__ == "__main__":
    main()
