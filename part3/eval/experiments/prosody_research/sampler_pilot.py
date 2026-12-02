"""Apply the written rules of the sampler pilot and of its second step (seventh stage: README).

    python -m eval.experiments.prosody_research.sampler_pilot <sampler_ta out> <sampler_hi out> [--speaker <speaker.jsonl>]
    python -m eval.experiments.prosody_research.sampler_pilot <sampler2_ta out> --speaker <speaker.jsonl>     # step 2

Run ``measure`` on each run first. Every arm is the current handoff in one call; A has the generator's own settings
and each other arm changes one of them (``design.SAMPLER``). Two kinds of voice, two sets of criteria:

  the Part 2 speaker (a fast prompt)   F1 the facts and codes the plan hears; F2 no new pauses against A;
                                       F3 Part 2's speaker-similarity measure against the enrollment
  the slow development prompt          P1 facts and codes against A; P2 fewer unmarked pauses than A; P3 no larger
                                       share of places inside a fact with a pause; P4 similarity against the served prompt

F3 and P4 need the speaker job's output (``--speaker``); without it they are shown as not judged and nothing is
carried. Beside the rule: the paired gain in the share of a reply's facts heard, every arm against A.

Step 2 has the same criteria for its arms (``design.SPLIT``: the push towards the text and the push towards the prompt
set apart) and one more rule, printed when the run holds the arm: whether held silences under guidance 3.0 (H4G30)
take the place of H4 as the Tamil candidate of the held-out round (more facts than H4 over both lengths, no more
unmarked pauses, no phrase left silent).
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from eval.experiments.prosody_research import confirm as F
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import grid_check as GC
from eval.experiments.prosody_research import prompt_pilot as PP
from eval.experiments.prosody_research import slow_pilot as SP
from eval.experiments.prosody_research import speaker_check as K
from eval.experiments.prosody_research import summary as S
from eval.experiments.prosody_research.measure import Run, bootstrap

UNMARKED, INSIDE = 0.15, 0.10           # the bars the plan itself had to pass against A
SIMILARITY = -0.03                      # the lower end of the similarity difference may not be under this
EVERY = F.SINGLE + ("medium",)
SETTINGS = dict(D.SAMPLER, **{arm: {"text_push": pushes[0], "prompt_push": pushes[1]} for arm, pushes in D.SPLIT.items()})


def combination(out, voice: str, v: dict, arm: str = "H4G30", base: str = "H4") -> tuple[bool, str] | None:
    """Step 2's rule for the Tamil candidate: ``arm`` takes the place of ``base`` when it hears more facts over both
    lengths, has no more unmarked pauses (paired, upper end at most +0.15) and leaves no phrase silent."""
    if not any(r["arm"] == arm for r in v["asr"]):
        return None
    xs, n = F.facts(v["asr"], arm, EVERY)
    bs, _ = F.facts(v["asr"], base, EVERY)
    un = (v["pooled"].get(f"{arm} - {base}") or {}).get("unmarked_pauses") or {}
    grids = [r for r in GC.token_rows(Run(out)) if r["voice"] == voice and r["arm"] == arm and r["phrases"]]
    silent = sum(bool(r["unspoken"]) for r in grids)
    ok = xs > bs and bool(un.get("n")) and un["hi"] <= UNMARKED and bool(grids) and silent == 0
    return ok, (f"facts over both lengths {xs} against {bs} of {n}; unmarked pauses per reply, {arm} − {base} {F.interval(un)}; "
                f"a phrase left silent in {silent} of {len(grids)} clips")


def facts_gain(rows: list[dict], arm: str, base: str = "A") -> dict:
    """``arm`` minus ``base`` in the share of a reply's facts heard: replies with facts of every length, seeds averaged
    within a reply, bootstrap over replies."""
    def mean(a):
        per = {}
        for r in rows:
            if r["arm"] == a and int(r["facts"]):
                per.setdefault(r["case"], []).append(int(r["facts_heard"]) / int(r["facts"]))
        return {c: statistics.fmean(v) for c, v in per.items()}
    x, y = mean(arm), mean(base)
    both = sorted(set(x) & set(y))
    return bootstrap([x[c] - y[c] for c in both], f"sampler|facts|{arm}|{base}|{rows[0]['voice'] if rows else ''}")


def similarity(speaker: list[dict] | None, run: str, voice: str, arm: str, field: str) -> dict | None:
    """The row of the speaker table for one arm: mean, clips under Part 2's bar, and the paired difference to A."""
    if not speaker:
        return None
    rows = [r for r in speaker if r["run"] == run and r["voice"] == voice and field in r]
    return next((r for r in K.summary(rows, "A", EVERY, field) if r["arm"] == arm), None)


def same_speaker(sim: dict | None) -> tuple[bool | None, str]:
    if sim is None:
        return None, "not judged (no speaker table)"
    d = sim.get("difference") or {}
    ok = bool(d.get("n")) and d["lo"] >= SIMILARITY and sim["under_bar"] == 0
    return ok, f"{sim['mean']:.3f}, arm − A {d.get('mean', float('nan')):+.3f} [{d.get('lo', float('nan')):+.3f}, {d.get('hi', float('nan')):+.3f}], {sim['under_bar']} under {K.ECAPA_BAR}"


def judge_fast(v: dict, arm: str, plan: str, sim) -> dict:
    """{criterion: (holds, the figures it rests on)} for one setting in the Part 2 speaker's voice."""
    xs, n = F.facts(v["asr"], arm, F.SINGLE)
    ps, _ = F.facts(v["asr"], plan, F.SINGLE)
    xm, nm = F.facts(v["asr"], arm, ("medium",))
    pm, _ = F.facts(v["asr"], plan, ("medium",))
    am, _ = F.facts(v["asr"], "A", ("medium",))
    xc, nc = SP.codes(v["asr"], arm)
    pc, _ = SP.codes(v["asr"], plan)
    c = v["pooled"].get(f"{arm} - A", {})
    un, inside = c.get("unmarked_pauses") or {}, c.get("inside_group_pauses") or {}
    f3, text = same_speaker(sim)
    return {"F1 facts and codes, against the plan": (xs >= ps - 2 and xm >= pm - 1 and xm >= am and xc >= pc - 1,
                                                     f"single {xs} against {ps} of {n}; 15–25 s {xm} against {pm} (A {am}) of {nm}; codes {xc} against {pc} of {nc}"),
            "F2 no new pauses, arm − A": (bool(un.get("n")) and un["hi"] <= UNMARKED and (not inside.get("n") or inside["hi"] <= INSIDE),
                                         f"unmarked {F.interval(un)}; inside a fact {F.interval(inside)}"),
            "F3 speaker similarity to the enrollment": (f3, text)}


def judge_slow(v: dict, rows: dict, arm: str, sim) -> dict:
    """{criterion: (holds, the figures it rests on)} for one setting in the slow development prompt."""
    xs, n = F.facts(v["asr"], arm, F.SINGLE)
    as_, _ = F.facts(v["asr"], "A", F.SINGLE)
    xc, nc = SP.codes(v["asr"], arm)
    ac, _ = SP.codes(v["asr"], "A")
    un = (v["pooled"].get(f"{arm} - A", {}).get("unmarked_pauses")) or {}
    mine, theirs = rows[arm]["inside"], rows["A"]["inside"]
    p4, text = same_speaker(sim)
    return {"P1 facts and codes, against A": (xs >= as_ - 2 and xc >= ac - 1, f"facts {xs} against {as_} of {n}; codes {xc} against {ac} of {nc}"),
            "P2 unmarked pauses per reply, arm − A": (bool(un.get("n")) and un["hi"] < 0, F.interval(un)),
            "P3 places inside a fact with a pause": (PP.share(mine) <= PP.share(theirs) + 1e-12, f"{mine[0]}/{mine[1]} against {theirs[0]}/{theirs[1]}"),
            "P4 speaker similarity to the served prompt": (p4, text)}


def verdict(j: dict) -> str:
    flags = [f for f, _ in j.values()]
    return "not judged" if any(f is None for f in flags) else "yes" if all(flags) else "no"


def cell(flag, text) -> str:
    return f"{text}: {'not judged' if flag is None else F.yes(flag)}"


def chosen(passed: list[str], v: dict) -> str | None:
    """Among the settings that pass: the most facts over all development replies; if level, fewer steps; if still
    level, the guidance nearer the default."""
    if not passed:
        return None
    def key(arm):
        gen = SETTINGS[arm]
        away = abs(gen.get("guidance_scale", 2.0) - 2.0) + abs(gen.get("text_push", 2.0) - 2.0) + abs(gen.get("prompt_push", 2.0) - 2.0)
        return (-F.facts(v["asr"], arm, EVERY)[0], gen.get("num_step", 32), away, arm)
    return sorted(passed, key=key)[0]  # noqa: FURB192 - empty input raises IndexError today


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outs", nargs="+", type=Path)
    p.add_argument("--speaker", type=Path, help="speaker.jsonl of the speaker job over these runs")
    p.add_argument("--held-out", action="store_true", help="a held-out test: a setting holds in a language's slow voices when it holds in two of three")
    a = p.parse_args()
    F.CODE_KEY = F.CODES["split"]
    speaker = K.read_jsonl(a.speaker) if a.speaker else None
    text = ["# The generator's settings in one call: the sampler pilot", "",
            "Development replies, three seeds; every arm is the current handoff in one call. Codes read with names written together counted.", ""]
    carried, slow_votes = [], {}
    for out in a.outs:
        clips, asr, bounds, bind = S.load(out)
        voices = F.load([out])
        for voice in F.order(voices):
            v, lang, run = voices[voice], PP.lang_of(voice), out.parent.name
            control = voice.startswith("fleurs_")                     # the FLEURS control of a held-out round: judged as the Part 2 speaker is, reported
            fast = voice in D.PART2_VOICE.values() or control
            plan = D.CARRIED[lang]
            arms = [x for x in SETTINGS if any(c["arm"] == x and c["voice"] == voice for c in clips)]
            kinds = EVERY if fast else F.SINGLE
            held = [x for x in ("H4", "H4G30") if fast and any(c["arm"] == x and c["voice"] == voice for c in clips)]
            rows = {x: S.arm_row(clips, asr, bounds, voice, x, F.SINGLE) for x in ["A"] + ([plan] if fast else []) + held + arms}
            field = "similarity_enrollment" if fast and not control else "similarity"
            judged = {x: (judge_fast(v, x, plan, similarity(speaker, run, voice, x, field)) if fast
                          else judge_slow(v, rows, x, similarity(speaker, run, voice, x, field))) for x in arms}
            names = list(next(iter(judged.values()))) if judged else []
            kind = "the FLEURS control, reported" if control else "the Part 2 speaker, a fast prompt" if fast else "a slow prompt"
            text += [f"**{lang}, {voice} ({kind}), run {run} ({bind.get('job_id')})**", "",
                     "| setting | " + " | ".join(names) + " | all hold |", "|---|" + "---|" * (len(names) + 1)]
            for x in arms:
                text.append(f"| {x} {SETTINGS[x]} | " + " | ".join(cell(f, t) for f, t in judged[x].values()) + f" | {verdict(judged[x])} |")
            passed = [x for x in arms if verdict(judged[x]) == "yes" and x != "X22"]      # X22 is the equal-push control, never a candidate
            if not fast:
                for x in arms:
                    slow_votes.setdefault((lang, x), []).append(verdict(judged[x]))
            pick = chosen(passed, v)
            waiting = any(verdict(judged[x]) == "not judged" for x in arms)
            text += ["", f"**{voice}: " + ("the speaker criterion is not judged yet." if waiting else
                                           f"carried to a held-out test: {pick} (passing: {', '.join(passed)})." if pick else "no setting is carried.") + "**", ""]
            if pick and not control:
                carried.append((voice, pick))
            both = combination(out, voice, v) if fast else None
            if both is not None:
                text += [(f"**Held silences under guidance 3.0 against held silences alone ({voice}):** {both[1]}: "
                         f"{'H4G30 takes the place of H4 as the candidate' if both[0] else 'H4 stays the candidate'}."), ""]
            text += [("| arm | facts heard: single | 15–25 s | share of a reply's facts heard, arm − A | codes exact | dropped phrases | marks with a pause | "
                     "unmarked pauses per reply | places inside a fact with a pause | syllables/s | seconds of a reply | seconds to generate |"),
                     "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for x in rows:  # noqa: PLC0206 - mutates the lists, not the dict
                r = rows[x]
                if not r:
                    continue
                xs, n = F.facts(v["asr"], x, F.SINGLE)
                xm, nm = F.facts(v["asr"], x, ("medium",))
                xc, nc = SP.codes(v["asr"], x)
                dropped = F.total(v["asr"], x, kinds, "dropped_phrases")
                gain = "–" if x == "A" else F.interval(facts_gain(v["asr"], x))
                text.append(f"| {x} | {xs}/{n} | {f'{xm}/{nm}' if nm else '–'} | {gain} | {xc}/{nc} | {dropped} | {S.cell(*r['marked'])} | {r['unmarked'][0] / r['n']:.2f} | "
                            f"{r['inside'][0]}/{r['inside'][1]} | {r['articulation']:.2f} | {r['seconds']:.1f} | {r['latency']:.2f} |")
            text += ["", "| contrast (single replies) | marks with a pause | unmarked pauses per reply | pauses inside a fact per reply | syllables/s | seconds |",
                     "|---|---|---|---|---|---|"]
            for x in arms:
                c = v["pooled"].get(f"{x} - A")
                if c:
                    text.append(f"| {x} − A | " + " | ".join(F.interval(c.get(k)) for k in (
                        "marked_pause_share", "unmarked_pauses", "inside_group_pauses", "articulation_rate", "seconds")) + " |")
            text.append("")
    if a.held_out:
        text += ["**Held-out rule (P1 to P4 in at least two of a language's three slow voices):** " + "; ".join(
            f"{lang}, {x}: {v.count('yes')} of {len(v)} voices, {'holds' if v.count('yes') >= min(2, len(v)) else 'not judged' if 'not judged' in v else 'does not hold'}"
            for (lang, x), v in sorted(slow_votes.items()) if x != "X22") + ".", ""]
    text.append("**Carried: " + ("; ".join(f"{voice}: {arm}" for voice, arm in carried) if carried else "nothing") + ".**")
    print("\n".join(text))


if __name__ == "__main__":
    main()
