"""Apply the written rules of the eighth stage's pilot: layer-disentangled guidance (README, "Eighth stage").

    python -m eval.experiments.prosody_research.layer_pilot <layer_fast out> [<layer_slow out> ...] --speaker <speaker.jsonl>
    python -m eval.experiments.prosody_research.layer_pilot <held-out out> ... --speaker <speaker.jsonl> --held-out

Run ``measure`` on each run first, and Part 2's speaker measure over them. Three kinds of arm:

  one call, Part 2 speaker    X41 (text 4.0, prompt 1.0 on every codebook layer), Lc41 (the same on layers 0-1 only),
                              L1c41 (layer 0 only), Lc41f3 (Lc41 with the prompt at 3.0 on layers 2-7): the pilot's F1
                              to F3, and the voice against X41 (similarity to the enrollment, paired)
  the architecture            H4X41, H4Lc41: the plan's short held silences in one call with those pushes; the grid
                              pilot's K1 to K4 against the plan and A, and F3; beside them H4 (the same holds, the
                              package's pushes)
  one call, a slow prompt     X20, Lc20, Lc40: P1 to P4

X22 (both pushes at 2.0 through the three-row path) is the control of every split arm: a difference from A is put down
to the pushes only when it is larger than X22's.

The ninth stage (README): the voice-anchored arms V42, V62, V82 (one call), H4V42, H4V62 (the architecture), AtV42 and
HtV42 (the tightened slow prompt) are judged by the same criteria; V22 is their control; N1 sets each against the
eighth stage's arm at the same pushes (paired, across runs when that arm ran elsewhere), and the ninth stage's
choice is printed after the tables.

``--held-out``: the held-out round on ``cases_*_v7`` (README). The same criteria for the carried arms; the FLEURS
control judged by them and reported (its speaker measure against its served prompt); a slow arm holds for slow
prompts in a language when P1 to P4 hold in at least two of its three held-out voices.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from eval.experiments.prosody_research import confirm as F
from eval.experiments.prosody_research import cut_pitch as CP
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import grid_pilot as GP
from eval.experiments.prosody_research import pitch as P
from eval.experiments.prosody_research import sampler_pilot as SPI
from eval.experiments.prosody_research import slow_pilot as SP
from eval.experiments.prosody_research import speaker_check as K
from eval.experiments.prosody_research import summary as S

ONE_CALL = ("X41", "X42", "X62", "X63", "X84", "Lc41", "L1c41", "Lc41f3", "V42", "V62", "V82", "Y4205", "Y421", "Y422")
ARCHITECTURE = ("H4X41", "H4Lc41", "H4X42", "S4X42", "S4Lc41", "S4X42c", "S4X42p", "S4V42p", "S4X42pr", "S4Lc41pr", "S4X42pm", "S4X42pk", "S4X42prk", "S4X42pmk",
                "H4V42", "H4V62", "H4Lc41r", "H4X42r", "H4Y4205", "H4Y421", "H4Y422")
SENTENCE = ("S4X42", "S4Lc41", "S4X42c", "S4X42p", "S4V42p", "S4X42pr", "S4Lc41pr", "S4X42pm", "S4X42pk", "S4X42prk", "S4X42pmk")
SLOW = ("X20", "Lc20", "Lc40", "X42", "X62", "X63", "V42", "V62")
CONTROL = "X22"
CONTROLS = ("X22", "V22", "Y420")          # both pushes at 2.0 through the three-row path: the eighth stage's order, the ninth's


def described(arm: str) -> str:
    if arm in D.BOOSTED:
        return "text {:g}, prompt {:g}, voice alone {:g}".format(*D.BOOSTED[arm])
    if arm in D.GRID and isinstance(D.GRID[arm].get("split"), dict) and "voice" in D.GRID[arm]["split"]:
        s = D.GRID[arm]["split"]
        return f"short held silences; text {s['text']:g}, prompt {s['prompt']:g}, voice alone {s['voice']:g}"
    if arm in D.ANCHORED:
        return f"voice-anchored: text {D.ANCHORED[arm][0]:g}, prompt {D.ANCHORED[arm][1]:g}"
    if arm in D.GRID and isinstance(D.GRID[arm].get("split"), dict) and D.GRID[arm]["split"].get("anchor") == "voice":
        s = D.GRID[arm]["split"]
        return f"short held silences; voice-anchored, text {s['text']:g}, prompt {s['prompt']:g}"
    if arm in D.LAYERED:
        x, p = D.LAYERED[arm]["text"], D.LAYERED[arm]["prompt"]
        k = sum(1 for a, b in zip(x, p) if (a, b) == (x[0], p[0]))
        return f"layers 0–{k - 1}: text {x[0]:g}, prompt {p[0]:g}; layers {k}–7: text {x[-1]:g}, prompt {p[-1]:g}"
    if arm in D.SPLIT:
        return f"text {D.SPLIT[arm][0]:g}, prompt {D.SPLIT[arm][1]:g}"
    if arm in D.GRID and D.GRID[arm].get("split"):
        s = D.GRID[arm]["split"]
        room = {"call": "; the one call's frames", "mid": "; the middle room"}.get(D.GRID[arm].get("room"), "")
        carry = "; the last phrase carried into the next call" if D.GRID[arm].get("carry") else ""
        return "short held silences; " + (f"text {s[0]:g}, prompt {s[1]:g}" if isinstance(s, list) else "pushes of Lc41") + room + carry
    return arm


ONE_CALL_OF = {"S4X42": "H4X42", "S4Lc41": "H4Lc41", "S4X42c": "H4X42", "S4X42p": "H4X42", "S4V42p": "H4X42", "S4X42pr": "H4X42", "S4Lc41pr": "H4X42", "S4X42pm": "H4X42",
                   "S4X42pk": "H4X42", "S4X42prk": "H4X42", "S4X42pmk": "H4X42"}     # a sentence arm and the same holds and pushes in one call
FIRST_AUDIO_MEAN = 1.3
CARRIED_TWIN = {"S4X42pk": "S4X42p", "S4X42prk": "S4X42pr", "S4X42pmk": "S4X42pm", "StW331pk": "StW331p", "StW331pmk": "StW331pm", "StW331pkc": "StW331pk"}    # the same arm without the carry


def first_audio(d, voice, arm, base) -> tuple[bool, str]:
    """The sentence pilot's L (README): on the 15-25 s messages, seconds to the first audio of ``arm`` − ``base``,
    paired per message (repeats averaged), the upper end below 0, and ``arm``'s mean no more than 1.3 s."""
    from eval.experiments.prosody_research.measure import bootstrap
    by = {}
    for c in d["clips"]:
        if c["voice"] == voice and c["kind"] == "medium" and c["arm"] in (arm, base):
            first = c["first_audio_seconds"] if c.get("first_audio_seconds") is not None else c["generation_seconds"]
            by.setdefault(c["arm"], {}).setdefault(c["case"], []).append(first)
    cases = sorted(set(by.get(arm, {})) & set(by.get(base, {})))
    if not cases:
        return False, "no 15–25 s message"
    diff = bootstrap([statistics.fmean(by[arm][k]) - statistics.fmean(by[base][k]) for k in cases], f"first_audio|{voice}|{arm}|{base}")
    mine = statistics.fmean(x for k in by[arm] for x in by[arm][k])
    return diff["hi"] < 0 and mine <= FIRST_AUDIO_MEAN, f"{mine:.2f} s; − {base} {F.interval(diff)}"


def mean_similarity(speaker, run, voice, arm, field) -> float | None:
    rows = [r for r in speaker or [] if r["run"] == run and r["voice"] == voice and r["arm"] == arm and field in r]
    return statistics.fmean(r[field] for r in rows) if rows else None


def against(speaker, run, voice, arm, base, field) -> dict | None:
    """``arm`` − ``base`` in similarity, paired per reply over all lengths."""
    rows = [r for r in speaker or [] if r["run"] == run and r["voice"] == voice and field in r]
    got = next((r for r in K.summary(rows, base, SPI.EVERY, field) if r["arm"] == arm), None)
    return (got or {}).get("difference")


def pick(passed, speaker, run, voice, field, v) -> str | None:
    """Among the arms that pass: the higher mean similarity; if level to three decimals, more facts over both lengths."""
    if not passed:
        return None
    key = lambda a: (round(mean_similarity(speaker, run, voice, a, field) or 0.0, 3), F.facts(v["asr"], a, SPI.EVERY)[0], a)
    return max(passed, key=key)


def choice_for(d) -> dict:
    """The choice file of the round a run belongs to: the ninth stage's (``anchor_choice.json``) for its tables, else the
    eighth stage's (``layer_choice.json``)."""
    design = str((d.get("bind") or {}).get("design") or "")
    eleventh = lambda: json.loads((D.HERE / "eleventh_choice.json").read_text(encoding="utf-8"))
    pick = (D.replicate_choice if design.startswith("replicate") else eleventh if design.startswith("eleventh_confirm")
            else D.midroom_choice if design.startswith("midroom_confirm")
            else D.carry_choice if design.startswith("carry_confirm")
            else D.tenth_choice if design.startswith("tenth_confirm")
            else D.ninth_choice if design.startswith("ninth_confirm")
            else D.anchor_choice if design.startswith("anchor_confirm") else D.layer_choice)
    return pick().get(d["lang"]) or {}


def fast_voice(d, voice, speaker, text, control=False, held_out=False) -> dict:
    v, plan, run = d["voices"][voice], d["plan"], d["out"].parent.name
    present = lambda a: any(c["arm"] == a and c["voice"] == voice for c in d["clips"])
    field = "similarity" if control else "similarity_enrollment"
    out = {"voice": voice, "lang": d["lang"], "control": control, "run": run, "field": field}
    if control:
        text += [f"*{voice} is the FLEURS control: judged by the same criteria, reported, never carried; its speaker measure is against its served prompt.*", ""]
    # one call
    arms = [a for a in ONE_CALL if present(a)]
    judged = {a: SPI.judge_fast(v, a, plan, SPI.similarity(speaker, run, voice, a, field)) for a in arms}
    names = list(next(iter(judged.values()))) if judged else []
    text += [f"**{d['lang']}, {voice}, one call (run {run}, {d['bind'].get('job_id')})**", "",
             "| arm | " + " | ".join(names) + " | voice against X41 (similarity to the enrollment, paired) | all hold |", "|---|" + "---|" * (len(names) + 2)]
    for a in arms:
        vs = against(speaker, run, voice, a, "X41", field) if a != "X41" else None
        text.append(f"| {a} ({described(a)}) | " + " | ".join(SPI.cell(f, t) for f, t in judged[a].values())
                    + f" | {F.interval(vs) if vs else '–'} | {SPI.verdict(judged[a])} |")
    passed = [a for a in arms if SPI.verdict(judged[a]) == "yes"]
    score = lambda a: (round(mean_similarity(speaker, run, voice, a, field) or 0.0, 3), F.facts(v["asr"], a, SPI.EVERY)[0])
    out["one_call_passing"] = {a: score(a) for a in passed}
    choice = choice_for(d)
    only = choice.get("judged_one_call") if held_out else None
    if only:                                                          # the arm named before the round's audio; the others reported
        text += [f"*The one-call arm this round judges is {only} (the round's choice file, written before its audio); the others are reported.*", ""]
        passed = [a for a in passed if a == only]
    out["one_call"] = pick(passed, speaker, run, voice, field, v)
    waiting = any(SPI.verdict(judged[a]) == "not judged" for a in arms)
    text += ["", f"**One call, {voice}: " + ("not judged yet (no speaker table)." if waiting else
                                             f"carried: {out['one_call']} (passing: {', '.join(passed)})." if out["one_call"] else "nothing carried.") + "**", ""]
    # the architecture
    archs = [a for a in ARCHITECTURE if present(a)]
    rows = {}
    for a in archs:
        j = GP.judge(d, voice, a)
        if a in SENTENCE:                                             # several calls: the phrases left silent are in the clip's record
            rows_ = [t for rid, t in d["run"].tts.items() if d["run"].requests.get(rid, {}).get("arm") == a and d["run"].requests[rid]["voice"] == voice
                     and (t.get("grid") or {}).get("sentences")]
            silent = sum(any(m["unspoken"] for m in t["grid"]["sentences"]) for t in rows_)
            j["K4 every phrase spoken"] = (bool(rows_) and silent <= 0.01 * len(rows_), f"a phrase left silent in {silent} of {len(rows_)} clips")
            if present(ONE_CALL_OF[a]):
                j["L first audio, 15–25 s"] = first_audio(d, voice, a, ONE_CALL_OF[a])
            twin = CARRIED_TWIN.get(a)
            if twin and present(twin):                                # the eleventh line: the rise in pitch at the joins against the arm without the carry
                r = CP.joins(d["run"], a, twin, voice)
                j[f"J rise in pitch at the joins, arm − {twin} (st)"] = (bool(r) and r["hi"] < 0, f"{F.interval(r)} ({r.get('joins', 0)} joins)" if r else "no join")
        j["F3 speaker similarity to the enrollment"] = SPI.same_speaker(SPI.similarity(speaker, run, voice, a, field))
        rows[a] = j
    if rows:
        names = list(next(iter(rows.values())))
        text += [f"**{d['lang']}, {voice}, the architecture: the plan's structure in one call**", "",
                 "| arm | " + " | ".join(names) + " | all hold |", "|---|" + "---|" * (len(names) + 1)]
        for a in archs:
            text.append(f"| {a} ({described(a)}) | " + " | ".join(SPI.cell(f, t) for f, t in rows[a].values()) + f" | {SPI.verdict(rows[a])} |")
        passed = [a for a in archs if SPI.verdict(rows[a]) == "yes"]
        judged = choice.get("judged_architecture") if held_out else None
        if judged:                                                    # the arms named before the round's audio; the others are references
            judged = [judged] if isinstance(judged, str) else list(judged)
            text += [f"*The architecture arms this round judges: {', '.join(judged)} (written before its audio); the others are reported.*", ""]
            out["judged_architecture"] = {a: SPI.verdict(rows[a]) for a in judged if a in rows}
            passed = [a for a in passed if a in judged]
        out["architecture_passing"] = {a: (round(mean_similarity(speaker, run, voice, a, field) or 0.0, 3), F.facts(v["asr"], a, SPI.EVERY)[0]) for a in passed}
        out["architecture"] = pick(passed, speaker, run, voice, field, v)
        waiting = any(SPI.verdict(rows[a]) == "not judged" for a in archs)
        text += ["", f"**The architecture, {voice}: " + ("not judged yet (no speaker table)." if waiting else
                                                         f"carried: {out['architecture']} (passing: {', '.join(passed)})." if out["architecture"] else "nothing carried.") + "**", ""]
    # every arm, side by side
    every = ["A", plan, "H4"] + archs + list(CONTROLS) + arms
    every = [a for a in every if present(a)]
    out["counts"] = {a: F.facts(v["asr"], a, SPI.EVERY)[0] + SP.codes(v["asr"], a)[0] for a in every}
    out["arms"] = every
    pitch = P.rows(d["run"], voice, every, cut_arm=plan)
    text += [("| arm | facts: single | 15–25 s | codes | dropped phrases | marks with a pause | silence at a mark (ms) | unmarked pauses per reply | "
             "inside a fact | syllables/s | seconds of a reply | generation: single / 15–25 s (s) | similarity to the enrollment | rise in pitch after a comma, arm − plan (st) |"),
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for a in every:
        one, mid = (S.arm_row(d["clips"], d["asr"], d["bounds"], voice, a, k) for k in (F.SINGLE, ("medium",)))
        if not one:
            continue
        xs, n = F.facts(v["asr"], a, F.SINGLE)
        xm, nm = F.facts(v["asr"], a, ("medium",))
        xc, nc = SP.codes(v["asr"], a)
        sim = mean_similarity(speaker, run, voice, a, field)
        reset = P.compare(pitch, plan, a)["reset"] if a != plan else None
        text.append(f"| {a} | {xs}/{n} | {xm}/{nm} | {xc}/{nc} | {F.total(v['asr'], a, SPI.EVERY, 'dropped_phrases')} | {S.cell(*one['marked'])} | {one['marked_gap_ms']} | "
                    f"{one['unmarked'][0] / one['n']:.2f} | {one['inside'][0]}/{one['inside'][1]} | {one['articulation']:.2f} | {one['seconds']:.1f} | "
                    f"{one['latency']:.2f} / {mid['latency'] if mid else float('nan'):.2f} | {'–' if sim is None else f'{sim:.3f}'} | {F.interval(reset) if reset else '–'} |")
    text += ["", "| contrast (single replies) | marks with a pause | unmarked pauses per reply | pauses inside a fact per reply | seconds of a reply |", "|---|---|---|---|---|"]
    for a in [x for x in every if x not in ("A", plan)]:
        c = v["pooled"].get(f"{a} - A")
        if c:
            text.append(f"| {a} − A | " + " | ".join(F.interval(c.get(k)) for k in ("marked_pause_share", "unmarked_pauses", "inside_group_pauses", "seconds")) + " |")
    text.append("")
    return out


def slow_voice(out_dir, voice, voices, clips, asr, bounds, bind, speaker, text) -> dict:
    v, run = voices[voice], Path(out_dir).parent.name
    present = lambda a: any(c["arm"] == a and c["voice"] == voice for c in clips)
    arms = [a for a in SLOW + CONTROLS if present(a)]
    rows = {a: S.arm_row(clips, asr, bounds, voice, a, F.SINGLE) for a in ["A"] + arms}
    judged = {a: SPI.judge_slow(v, rows, a, SPI.similarity(speaker, run, voice, a, "similarity")) for a in arms}
    names = list(next(iter(judged.values()))) if judged else []
    text += [f"**{PP_lang(voice)}, {voice}, a slow prompt (run {run}, {bind.get('job_id')})**", "",
             "| arm | " + " | ".join(names) + " | all hold |", "|---|" + "---|" * (len(names) + 1)]
    for a in arms:
        text.append(f"| {a} ({described(a)}){' (control)' if a in CONTROLS else ''} | " + " | ".join(SPI.cell(f, t) for f, t in judged[a].values())
                    + f" | {SPI.verdict(judged[a])} |")
    passed = [a for a in arms if a not in CONTROLS and SPI.verdict(judged[a]) == "yes"]
    fall = lambda a: (v["pooled"].get(f"{a} - A", {}).get("unmarked_pauses") or {}).get("mean", 0.0)
    chosen = min(passed, key=lambda a: (fall(a), a)) if passed else None
    slow_passing = {a: fall(a) for a in passed}
    waiting = any(SPI.verdict(judged[a]) == "not judged" for a in arms if a not in CONTROLS)
    text += ["", f"**{voice}: " + ("not judged yet (no speaker table)." if waiting else
                                   f"carried: {chosen} (passing: {', '.join(passed)})." if chosen else "nothing carried.") + "**", "",
             "| arm | facts | codes | unmarked pauses per reply | arm − A | places inside a fact with a pause | marks with a pause | seconds | similarity to the served prompt |",
             "|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    for a in ["A"] + arms:
        r = rows[a]
        xs, n = F.facts(v["asr"], a, F.SINGLE)
        xc, nc = SP.codes(v["asr"], a)
        c = (v["pooled"].get(f"{a} - A") or {}).get("unmarked_pauses")
        sim = mean_similarity(speaker, run, voice, a, "similarity")
        text.append(f"| {a} | {xs}/{n} | {xc}/{nc} | {r['unmarked'][0] / r['n']:.2f} | {F.interval(c) if c else '–'} | {r['inside'][0]}/{r['inside'][1]} | "
                    f"{S.cell(*r['marked'])} | {r['seconds']:.1f} | {'–' if sim is None else f'{sim:.3f}'} |")
    text.append("")
    return {"voice": voice, "slow": chosen, "slow_passing": slow_passing, "run": run, "arms": arms}


SLOWFIX = ("AtX42", "HtX42", "AtV42", "HtV42", "HtY4205", "HtY421", "HtY422", "Hs", "HsX42", "HsY421", "HtW421", "HtW422", "HtW431", "HtW331",
           "StW331p", "StW331pm", "StW331pk", "StW331pmk", "HtW331c", "StW331pkc")
SLOWFIX_REFERENCE = ("At", "Ht")
SLOWSENT = ("StW331p", "StW331pm", "StW331pk", "StW331pmk", "StW331pkc")   # the tenth line: HtW331 one call per sentence (k: the eleventh's carried phrase; c: the twelfth's served seconds for codes)
SLOWSENT_REFERENCE = "HtW331"                 # ... and the same holds and pushes in one call (M1's and L's reference)
MARKS_FLOOR = -0.10


def slowfix_voice(out_dir, voice, voices, clips, asr, bounds, bind, speaker, text, only=None) -> dict:
    """The third line: the tightened prompt with the push towards the text. S1 to S3 and S6 are P1 to P4; S4 the marks
    with a pause against A (lower end not under ``MARKS_FLOOR``); S5, for an arm with held silences, every phrase
    spoken. Among the arms that pass all of them: the largest fall in unmarked pauses."""
    from eval.experiments.prosody_research import grid_check as GC
    from eval.experiments.prosody_research.measure import Run
    v, run = voices[voice], Path(out_dir).parent.name
    present = lambda a: any(c["arm"] == a and c["voice"] == voice for c in clips)
    arms = [a for a in SLOWFIX_REFERENCE + SLOWFIX if present(a)]
    rows = {a: S.arm_row(clips, asr, bounds, voice, a, F.SINGLE) for a in ["A"] + arms}
    measured = Run(out_dir)
    tokens = [r for r in GC.token_rows(measured) if r["voice"] == voice]
    judged = {}
    for a in arms:
        j = SPI.judge_slow(v, rows, a, SPI.similarity(speaker, run, voice, a, "similarity"))
        marks = (v["pooled"].get(f"{a} - A") or {}).get("marked_pause_share") or {}
        j["S4 marks with a pause, arm − A"] = (bool(marks.get("n")) and marks["lo"] >= MARKS_FLOOR, F.interval(marks))
        grids = [r for r in tokens if r["arm"] == a and r["phrases"]]
        if a in SLOWSENT:                                             # several calls: the phrases left silent are in the clip's record
            grids = [t for rid, t in measured.tts.items() if measured.requests.get(rid, {}).get("arm") == a
                     and measured.requests[rid]["voice"] == voice and (t.get("grid") or {}).get("sentences")]
            silent = sum(any(m["unspoken"] for m in t["grid"]["sentences"]) for t in grids)
            j["S5 every phrase spoken"] = (bool(grids) and silent <= 0.01 * len(grids), f"a phrase left silent in {silent} of {len(grids)} clips")
            xm, nm = F.facts(v["asr"], a, ("medium",))
            rm, _ = F.facts(v["asr"], SLOWSENT_REFERENCE, ("medium",))
            j[f"M1 facts, 15–25 s, against {SLOWSENT_REFERENCE}"] = (bool(nm) and xm >= rm - 1, f"{xm} against {rm} of {nm}")
            j["L first audio, 15–25 s"] = first_audio({"clips": clips}, voice, a, SLOWSENT_REFERENCE) if present(SLOWSENT_REFERENCE) else (False, "no reference")
        elif grids:
            silent = sum(bool(r["unspoken"]) for r in grids)
            j["S5 every phrase spoken"] = (silent <= 0.01 * len(grids), f"a phrase left silent in {silent} of {len(grids)} clips")
        judged[a] = j
    names = sorted({k for j in judged.values() for k in j})
    text += [f"**{PP_lang(voice)}, {voice}, the tightened prompt with the push towards the text (run {run}, {bind.get('job_id')})**", "",
             "| arm | " + " | ".join(names) + " | all hold |", "|---|" + "---|" * (len(names) + 1)]
    for a in arms:
        text.append(f"| {a}{' (reference)' if a in SLOWFIX_REFERENCE else ''} | " + " | ".join(SPI.cell(*judged[a][k]) if k in judged[a] else "–" for k in names)
                    + f" | {SPI.verdict(judged[a])} |")
    passed = [a for a in arms if a in SLOWFIX and SPI.verdict(judged[a]) == "yes"]
    if only:                                                          # a held-out round judges the arm named before its audio
        text += ["", f"*The arm this round judges is {only} (the round's choice file, written before its audio); the others are references.*"]
        passed = [a for a in passed if a == only]
    fall = lambda a: (v["pooled"].get(f"{a} - A", {}).get("unmarked_pauses") or {}).get("mean", 0.0)
    chosen = min(passed, key=lambda a: (fall(a), a)) if passed else None
    waiting = any(SPI.verdict(judged[a]) == "not judged" for a in arms if a in SLOWFIX and (not only or a == only))
    text += ["", f"**{voice}, the third line: " + ("not judged yet (no speaker table)." if waiting else
                                                   f"carried: {chosen} (passing: {', '.join(passed)})." if chosen else "nothing carried.") + "**", "",
             "| arm | facts | 15–25 s | codes | marks with a pause | unmarked pauses per reply | places inside a fact with a pause | unmarked pauses per 15–25 s message | seconds | seconds to generate | generation, 15–25 s (s) | similarity to the served prompt |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ["A"] + arms:
        r = rows[a]
        mid = S.arm_row(clips, asr, bounds, voice, a, ("medium",))
        xs, n = F.facts(v["asr"], a, F.SINGLE)
        xm, nm = F.facts(v["asr"], a, ("medium",))
        xc, nc = SP.codes(v["asr"], a)
        sim = mean_similarity(speaker, run, voice, a, "similarity")
        text.append(f"| {a} | {xs}/{n} | {xm}/{nm} | {xc}/{nc} | {S.cell(*r['marked'])} | {r['unmarked'][0] / r['n']:.2f} | {r['inside'][0]}/{r['inside'][1]} | "
                    f"{mid['unmarked'][0] / mid['n'] if mid else float('nan'):.2f} | {r['seconds']:.1f} | {r['latency']:.2f} | {mid['latency'] if mid else float('nan'):.2f} | "
                    f"{'–' if sim is None else f'{sim:.3f}'} |")
    text.append("")
    return {"voice": voice, "slow": chosen, "slow_passing": {a: fall(a) for a in passed}, "run": run, "arms": arms}


N1_PAIRS = (("V42", "X42"), ("V62", "X62"), ("V22", "X22"), ("H4V42", "H4X42"), ("H4V62", "H4X42"), ("HtV42", "HtX42"), ("AtV42", "AtX42"),
            ("Y4205", "X42"), ("Y421", "X42"), ("Y422", "X42"), ("Y420", "X42"), ("H4Y4205", "H4X42"), ("H4Y421", "H4X42"), ("H4Y422", "H4X42"),
            ("HtY4205", "HtX42"), ("HtY421", "HtX42"), ("HtY422", "HtX42"), ("S4V42p", "S4X42p"), ("HtW421", "HtY421"), ("HtW422", "HtX42"))


def paired(speaker, voice, a, run_a, b, run_b, field) -> dict | None:
    """``a`` in ``run_a`` − ``b`` in ``run_b`` in similarity, paired per reply and repeat (a reply's seed depends on the
    reply, the voice and the repeat, not the run), then averaged within a reply; intervals by bootstrap over replies."""
    from eval.experiments.prosody_research.measure import bootstrap
    by = {}
    for r in speaker or []:
        if r["voice"] == voice and field in r and r["kind"] in SPI.EVERY and (r["run"], r["arm"]) in ((run_a, a), (run_b, b)):
            by.setdefault(r["arm"], {}).setdefault(r["case"], {})[r["rep"]] = r[field]
    diffs = []
    for case in sorted(set(by.get(a, {})) & set(by.get(b, {}))):
        reps = sorted(set(by[a][case]) & set(by[b][case]))
        if reps:
            diffs.append(statistics.fmean(by[a][case][k] - by[b][case][k] for k in reps))
    return bootstrap(diffs, f"speaker|{field}|{run_a}|{voice}|{a}|{run_b}|{b}") if diffs else None


def runs_with(speaker, voice, arm, field) -> list[str]:
    return sorted({r["run"] for r in speaker or [] if r["voice"] == voice and r["arm"] == arm and field in r})


def ninth(carried, controls, speaker) -> list[str]:
    """The ninth stage (README): N1, the voice-anchored arm against the eighth stage's at the same pushes, and what is
    carried. ``carried``/``controls``: what ``fast_voice``, ``slow_voice`` and ``slowfix_voice`` returned."""
    text = ["## The ninth stage: the voice-anchored order against the eighth stage's (N1) and what is carried", "",
            "| voice | arm (run) | against (run) | similarity, paired | N1 (lower end above 0) |", "|---|---|---|---|---|"]
    fields = {}
    for c in carried + controls:
        fields[c["voice"]] = c.get("field") or "similarity"
    anchored_runs = {}
    for voice, field in sorted(fields.items()):
        for a, b in N1_PAIRS:
            for run_a in runs_with(speaker, voice, a, field):
                anchored_runs.setdefault(voice, set()).add(run_a)
                run_b = run_a if run_a in runs_with(speaker, voice, b, field) else (runs_with(speaker, voice, b, field) or [None])[-1]
                if run_b is None:
                    continue
                diff = paired(speaker, voice, a, run_a, b, run_b, field)
                if diff and diff.get("n"):
                    text.append(f"| {voice} | {a} ({run_a}) | {b} ({run_b}) | {F.interval(diff)} | {'yes' if diff['lo'] > 0 else 'no'} |")
    text += ["", "Choice (README, ninth stage):", ""]
    for c in carried:
        voice, field = c["voice"], fields.get(c["voice"], "similarity")
        if c.get("control") or voice not in fields:
            continue
        if voice in D.PART2_VOICE.values() and "one_call_passing" in c:
            run, counts = c["run"], c.get("counts") or {}
            ones = {k: v for k, v in c["one_call_passing"].items() if k in D.ANCHORED}
            best = max(ones, key=lambda k: (ones[k], k)) if ones else None
            if best:
                vs = paired(speaker, voice, best, run, "X42", run, field)
                better = bool(vs and vs.get("n") and (vs["lo"] > 0 or (vs["lo"] >= -0.01 and counts.get(best, 0) > counts.get("X42", 0))))
                text.append(f"- {voice}, one call: {best} passes F1 to F3; against X42 {F.interval(vs) if vs else '–'}, facts and codes "
                            f"{counts.get(best)} against {counts.get('X42')}: " + ("**replaces X42**" if better else "X42 stays"))
            elif any(a in D.ANCHORED for a in c.get("arms") or ()):
                text.append(f"- {voice}, one call: no voice-anchored arm passes F1 to F3; X42 stays")
            archs = {k: v for k, v in (c.get("architecture_passing") or {}).items() if k.startswith("H4V")}
            best = max(archs, key=lambda k: (archs[k], k)) if archs else None
            if best and c["lang"] == "ta":
                text.append(f"- {voice}, the architecture: {best} passes K1 to K4 and F3: **carried to a held-out round**")
            elif best:
                vs = paired(speaker, voice, best, run, "H4X42", run, field)
                ok = bool(vs and vs.get("n") and vs["lo"] >= -0.01)
                text.append(f"- {voice}, the architecture: {best} passes K1 to K4 and F3; against H4X42 {F.interval(vs) if vs else '–'}: "
                            + ("**carried beside H4X42**" if ok else "not carried"))
            elif any(a.startswith("H4V") for a in c.get("arms") or ()):
                text.append(f"- {voice}, the architecture: no voice-anchored arm passes K1 to K4 and F3")
    slow = {}                                                          # a slow voice's one-call and tightened arms, read together
    for c in carried:
        if "slow_passing" in c and any(a in D.ANCHORED or a.startswith(("AtV", "HtV")) for a in c.get("arms") or ()):
            m = slow.setdefault(c["voice"], {})
            m.update({k: v for k, v in c["slow_passing"].items() if k in D.ANCHORED or k.startswith(("AtV", "HtV"))})
    for voice, mine in sorted(slow.items()):
        if mine:
            best = min(mine, key=lambda k: (mine[k], k))
            text.append(f"- {voice}: {best} passes (fall in unmarked pauses {mine[best]:+.3f}; passing: {', '.join(sorted(mine))}): "
                        "**carried to the held-out slow voices**")
        else:
            text.append(f"- {voice}: no voice-anchored arm passes")
    return text + [""]


def PP_lang(voice: str) -> str:
    return voice.rsplit("_", 1)[-1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outs", nargs="+", type=Path)
    p.add_argument("--speaker", type=Path)
    p.add_argument("--held-out", action="store_true")
    a = p.parse_args()
    F.CODE_KEY = F.CODES["split"]
    speaker = K.read_jsonl(a.speaker) if a.speaker else None
    text = ["# Layer-disentangled guidance and the plan's structure in one call: the eighth stage's pilot", "",
            "Development replies, three seeds. Codes read with names written together counted.", ""]
    carried, controls = [], []
    for out in a.outs:
        clips, asr, bounds, bind = S.load(out)
        voices = F.load([out])
        for lang in sorted({PP_lang(v) for v in voices if v in D.PART2_VOICE.values()}):     # a run may hold both languages
            d = GP.load(out, lang)
            for voice in F.order(d["voices"]):
                if voice in D.PART2_VOICE.values():
                    carried.append(fast_voice(d, voice, speaker, text, held_out=a.held_out))
                elif voice.startswith("fleurs_") and (a.held_out or any((c["arm"] in D.ANCHORED or c["arm"] in D.BOOSTED or c["arm"] == "S4V42p") and c["voice"] == voice for c in d["clips"])):
                    controls.append(fast_voice(d, voice, speaker, text, control=True, held_out=a.held_out))
        for voice in sorted(voices):
            if voice not in D.PART2_VOICE.values() and not voice.startswith("fleurs_"):
                fix = any(c["arm"] in SLOWFIX and c["voice"] == voice for c in clips)
                one = any(c["arm"] in SLOW and c["voice"] == voice for c in clips)
                if fix:
                    only = None
                    design = str(bind.get("design") or "")
                    if a.held_out and design.startswith(("sentslow_confirm", "sentslow_replicate", "carry_confirm_slow", "served_confirm", "served_replicate")):
                        source = (D.carry_choice if design.startswith("carry_confirm_slow") else D.served_choice if design.startswith("served_")
                                  else D.sentslow_choice)
                        only = (source().get(PP_lang(voice)) or {}).get("slow_sentence")
                    carried.append(slowfix_voice(out, voice, voices, clips, asr, bounds, bind, speaker, text, only=only))
                if one or not fix:
                    carried.append(slow_voice(out, voice, voices, clips, asr, bounds, bind, speaker, text))
    # a language's runs are read together (README): the choice over every passing arm of a voice, from any run
    merged = {}
    for c in carried:
        m = merged.setdefault(c["voice"], {})
        for key in ("one_call_passing", "architecture_passing"):
            m.setdefault(key, {}).update(c.get(key) or {})
        m.setdefault("slow_passing", {}).update(c.get("slow_passing") or {})
    if not a.held_out and merged:
        text += ["**Across a language's runs** (the README rule: the higher mean similarity, then more facts; for a slow prompt the largest fall in unmarked pauses):", ""]
        for voice, m in sorted(merged.items()):
            best = lambda d: max(d, key=lambda k: (d[k], k)) if d else None
            slow = min(m["slow_passing"], key=lambda k: (m["slow_passing"][k], k)) if m["slow_passing"] else None
            text.append(f"- {voice}: one call {best(m['one_call_passing']) or 'nothing'}; the architecture {best(m['architecture_passing']) or 'nothing'}"
                        + (f"; slow prompt {slow or 'nothing'}" if m["slow_passing"] or not (m['one_call_passing'] or m['architecture_passing']) else ""))
        text.append("")
    if any(arm in D.ANCHORED or arm in D.BOOSTED or arm.startswith(("H4V", "AtV", "HtV", "H4Y", "HtY", "S4V", "HtW")) for c in carried + controls for arm in c.get("arms") or ()):
        text += ninth(carried, controls, speaker)
    if a.held_out:
        votes = {}
        for c in carried:
            if "slow" in c:
                votes.setdefault(PP_lang(c["voice"]), []).append(bool(c["slow"]))
        parts = [f"{c['voice']}: one call {'holds' if c.get('one_call') else 'does not hold'}, the architecture {'holds' if c.get('architecture') else 'does not hold'}"
                 for c in carried if "one_call" in c]
        parts += [f"slow prompts, {lang}: {sum(v)} of {len(v)} voices, {'holds' if sum(v) >= min(2, len(v)) else 'does not hold'}"
                  for lang, v in sorted(votes.items())]
        text += ["**Held-out round.** " + "; ".join(parts) + ".", ""]
    else:
        text.append("**Carried to the held-out round: " + "; ".join(
            f"{c['voice']}: " + ", ".join(f"{k} {c[k]}" for k in ("one_call", "architecture", "slow") if c.get(k)) for c in carried
            if any(c.get(k) for k in ("one_call", "architecture", "slow"))) + ".**")
    print("\n".join(text))


if __name__ == "__main__":
    main()
