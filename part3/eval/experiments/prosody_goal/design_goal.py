"""Request tables of the prosody_goal run, built from the study's helpers (``prosody_research.design``).

    python -m eval.experiments.prosody_research.design a1_ta_v1       # size and digests of a table (needs the E_ta lookup, below)
    python -m eval.experiments.prosody_goal.design_goal etl --xlit-dir <IndicXlit dir> --out a1_etl_ta.json   # build that lookup
    P_PAUSES=<p_infer folder> python -m eval.experiments.prosody_goal.design_goal size --table p6_hi_v1     # calls and GPU time of a table (l1_hi_v1, l1_ta_v1 too)

Importing this module registers the tables in ``design.EXTENSIONS`` (the study's ``DESIGNS`` stays its frozen set; the
job's ``--design`` reads both) and the folder of the re-frozen reply sets in ``cases.EXTRA_DIRS``.

A1 (README "A1. Probe of never-varied controls"): 60 replies per language (``refreeze.py``: the study's v1-v4 under the
v5 renderer), two voices (the Part 2 speaker, the slow development prompt), one seed (rep 0), and one thing changed per arm
against the as-is handoff ``M_comma``. Every arm says the same words:

  M_semi M_ellipsis M_dash M_double    the comma written ``;``, ``...``, `` -``, ``,,``  (a comma is a ``,`` before a space or the end)
  M_danda                              Hindi only: the full stop written ``।``
  L_none L_en                          ``language=`` None / "en" on the as-is text. ``L_ta`` / ``L_hi`` is the as-is request
                                       (the study always passed the voice's language): listed, never generated twice
  S_09 S_11                            ``speed=`` 0.9 / 1.1 (``S_10`` is ``M_comma``)
  E_ta                                 Tamil only: every plain English word written in Tamil letters, as the frontend's opt-in
                                       ``english_script`` policy does (``render.plain_english`` words, IndicXlit top-1 of the lowercased
                                       word). ``sidecar.build`` cannot carry that policy (``render`` has no ``english_translit``), so the
                                       swap is made on the handoff's tokens; the spoken words are the same, their script changes.
                                       ``align_words`` gives the aligner the Tamil spelling; ``etl`` records what was swapped.

The request ``language`` stays the voice's (alignment and the recogniser read it); ``gen_language`` is the generator's
argument, present only where it differs from that.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import sys
from pathlib import Path

from frontend.common.reading.render import plain_english
from frontend.handoff import Handoff

from eval.experiments.prosody_goal import l1_length as L1
from eval.experiments.prosody_goal import p_plan as PP
from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research import design as D

HERE = Path(__file__).parent
if HERE not in C.EXTRA_DIRS:
    C.EXTRA_DIRS.append(HERE)

MARK_ARMS = {"M_semi": ";", "M_ellipsis": "...", "M_dash": " -", "M_double": ",,"}
SPEED_ARMS = {"S_09": 0.9, "S_11": 1.1}
ARMS = {"ta": ("M_comma", *MARK_ARMS, "L_none", "L_ta", "L_en", *SPEED_ARMS, "E_ta"),
            "hi": ("M_comma", *MARK_ARMS, "M_danda", "L_none", "L_hi", "L_en", *SPEED_ARMS)}
COMMA, STOP = re.compile(r",(?=\s|$)"), re.compile(r"\.(?=\s|$)")
BASE = "M_comma"


def etl_path() -> Path:
    return Path(os.environ.get("A1_ETL") or HERE / "a1_etl_ta.json")


def etl_map() -> dict[str, str]:
    """{lowercased English word: its Tamil spelling} (IndicXlit top-1), built by ``etl`` below on the cluster."""
    path = etl_path()
    if not path.exists():
        raise FileNotFoundError(f"{path}: the English-word -> Tamil lookup of E_ta is not built (design_goal etl --xlit-dir ... --out {path})")
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------------------ texts
def english_words(h: Handoff) -> list[int]:
    """Token indices the ``english_script`` policy rewrites: plain English words (not capitals, camel case or facts)."""
    return [i for i, t in enumerate(h.tokens) if t.core and t.lang == "en" and t.kind == "word" and plain_english(t.core)]


def marked_text(h: Handoff, arm: str) -> str:
    text = h.text("current")
    if arm == "M_danda":
        return STOP.sub("।", text)
    return COMMA.sub(MARK_ARMS[arm].replace("\\", ""), text) if arm in MARK_ARMS else text


def tamil_letters(h: Handoff, lookup: dict[str, str]) -> tuple[Handoff, dict[str, str]]:
    """The handoff with its plain English words in Tamil letters (a word the lookup gives no Tamil for stays as it is)."""
    tokens, swapped = list(h.tokens), {}
    for i in english_words(h):
        t = tokens[i]
        native = lookup.get(t.core.lower())
        if native and re.search("[஀-௿]", native):
            tokens[i] = dataclasses.replace(t, text=t.lead + native + t.trail, core=native)
            swapped[t.core.lower()] = native
    return dataclasses.replace(h, tokens=tokens), swapped


def spoken_words(h: Handoff) -> list[str]:
    return [h.tokens[i].core for i in h.words()]


# ----------------------------------------------------------------------------------------------------------- tables
def a1_requests(d: str, lang: str, voices: tuple[str, ...], cases: list[dict], lookup: dict[str, str] | None = None) -> list[dict]:
    out = []
    for case in cases:
        h = C.handoff(case)
        for voice in voices:
            as_is = D.reply(d, case, BASE, "current", voice, 0, h)
            for arm in ARMS[lang]:
                if arm == BASE or arm.startswith("L_") and arm[2:] == lang:             # L_ta / L_hi: the request the study always made
                    out.append(dict(as_is, id=as_is["id"].replace(f".{BASE}.", f".{arm}.", 1), arm=arm) if arm != BASE else as_is)
                elif arm in MARK_ARMS or arm == "M_danda":
                    out.append(D.reply(d, case, arm, "current", voice, 0, h, text=marked_text(h, arm)))
                elif arm in ("L_none", "L_en"):
                    out.append(dict(D.reply(d, case, arm, "current", voice, 0, h), gen_language=None if arm == "L_none" else "en"))
                elif arm in SPEED_ARMS:
                    out.append(D.reply(d, case, arm, "current", voice, 0, h, speed=SPEED_ARMS[arm]))
                elif arm == "E_ta":
                    h2, swapped = tamil_letters(h, lookup if lookup is not None else etl_map())
                    out.append(dict(D.reply(d, case, arm, "current", voice, 0, h, text=h2.text("current")),
                                    align_words=spoken_words(h2), etl=swapped))
    return out


def a1(lang: str) -> list[dict]:
    """A1 for one language: the 60 re-frozen replies of ``cases_<lang>_a1.jsonl`` x (Part 2 speaker, slow development prompt)."""
    voices = (D.PART2_VOICE[lang], D.PROMPT_PILOT[lang][0])
    limit = int(os.environ.get("A1_LIMIT") or 0)                       # a smoke run: the first N replies only (another digest, another run folder)
    return a1_requests(f"a1_{lang}_v1", lang, voices, D._cases(f"{lang}_a1")[:limit or None])


D.EXTENSIONS.update(a1_ta_v1=lambda: a1("ta"), a1_hi_v1=lambda: a1("hi"))


# ------------------------------------------------------------------------------------------------------- P6 and L2
# P6 (README "P6 extrinsic gate", Amendment P6-1): Hindi only (P5 failed in Tamil). Replies v21 + v22, the Part 2 speaker and the study's
# three held-out slow Hindi voices, three seeds (reps 0-2, ``design.seed_for``). One thing changes between R and PP: where the plan cuts and
# how long the silence is (``p_plan``); text, structure of the request, the floor (``min_seconds`` at the p75 native rate) and the voice are R's.
#   A   the current handoff, one call (reference)
#   R   the study's Hindi carried plan (``design.carried_plan``: arm Fj under another name)
#   PP  P's plan: cuts at P's bin >= 2 outside protected groups, P's seconds as the silence
# L2 (README "L2"): replies v18, the same voices, three seeds: R and R2 = R + one extra minor cut in each unmarked run of >= 12 words, at
# P's highest-probability boundary. Every request records ``planned_cuts``, the boundary indices (``Handoff.boundaries()``) its plan cuts at, so
# an unplanned pause (>= 150 ms at an unmarked boundary that is no planned cut) can be told from a planned one.
P6_SETS, L2_SETS = ("hi_v21", "hi_v22"), ("hi_v18",)
GOAL_REPS = 3


def goal_voices(lang: str = "hi") -> tuple[str, ...]:
    return (D.PART2_VOICE[lang], *D.HELD_OUT_SLOW[lang])


def p_pauses_spec() -> str:
    spec = os.environ.get("P_PAUSES")
    if not spec:
        raise FileNotFoundError("P_PAUSES=<folder or file(s) of p_pauses_<set>.jsonl> (p_infer's output) is required to build this table")
    return spec


def goal_cases(sets: tuple[str, ...]) -> list[dict]:
    limit = int(os.environ.get("P6_LIMIT") or 0)                   # a smoke run: the first N replies only (another digest, another run folder)
    return [c for name in sets for c in D._cases(name)][:limit or None]


def with_cuts(row: dict, plan_rows: list[dict] | None) -> dict:
    return dict(row, planned_cuts=PP.planned_cuts(plan_rows) if plan_rows else [])


def p6_requests(d: str, cases: list[dict], per_case: dict, voices: tuple[str, ...], reps: int = GOAL_REPS, lang: str = "hi") -> list[dict]:
    floor = D.NATIVE_RATE[lang]["p75"]
    out = []
    for case in cases:
        h = C.handoff(case)
        per = per_case.get(case["id"])
        if per is None and len(h.words()) > 1:
            raise KeyError(f"{case['id']}: no P output (p_infer was not run on set {case['_set']})")
        rule, pplan = D.carried_plan(h, lang), PP.p_plan(h, per or {}, floor_rate=floor)
        if rule != PP.rows_for(h, PP.rule_cuts(h), floor_rate=floor):                    # the rule's cuts, rebuilt: must be the study's plan
            raise AssertionError(f"{case['id']}: p_plan's rule rows differ from design.carried_plan")
        for voice in voices:
            for rep in range(reps):
                rows = D.whole_if_single([with_cuts(D.reply(d, case, "A", "current", voice, rep, h), None),
                                          with_cuts(D.reply(d, case, "R", "joined", voice, rep, h, segments=rule), rule),
                                          with_cuts(D.reply(d, case, "PP", "joined", voice, rep, h, segments=pplan), pplan)])
                out += [dict(r, planned_cuts=r["planned_cuts"] if r["segments"] else []) for r in rows]
    return out


def l2_requests(d: str, cases: list[dict], per_case: dict, voices: tuple[str, ...], reps: int = GOAL_REPS, lang: str = "hi") -> list[dict]:
    floor = D.NATIVE_RATE[lang]["p75"]
    out = []
    for case in cases:
        h = C.handoff(case)
        rule, l2 = D.carried_plan(h, lang), PP.l2_plan(h, per_case[case["id"]], floor_rate=floor)
        for voice in voices:
            for rep in range(reps):
                rows = D.whole_if_single([with_cuts(D.reply(d, case, "R", "joined", voice, rep, h, segments=rule), rule),
                                          with_cuts(D.reply(d, case, "R2", "joined", voice, rep, h, segments=l2), l2)])
                out += [dict(r, planned_cuts=r["planned_cuts"] if r["segments"] else []) for r in rows]
    return out


def p6(lang: str = "hi") -> list[dict]:
    return p6_requests(f"p6_{lang}_v1", goal_cases(P6_SETS), PP.load_pauses(p_pauses_spec()), goal_voices(lang), int(os.environ.get("P6_REPS") or GOAL_REPS), lang)


def l2(lang: str = "hi") -> list[dict]:
    return l2_requests(f"l2_{lang}_v1", goal_cases(L2_SETS), PP.load_pauses(p_pauses_spec()), goal_voices(lang), int(os.environ.get("P6_REPS") or GOAL_REPS), lang)


D.EXTENSIONS.update(p6_hi_v1=lambda: p6("hi"), l2_hi_v1=lambda: l2("hi"))


# ------------------------------------------------------------------------------------------------------------------- L1
# L1 (README "L1 length model"): replies v19, both languages, the Part 2 speaker and the study's three held-out slow voices, three seeds.
#   A    the current handoff, one call (reference)
#   F    the plan the language carries (``design.carried_plan``: Hindi Fj = phrases with the fixed floor at the p75 native rate, Tamil Pj = phrases,
#        the generator's own length: the study carried no floor there), as it is
#   L    the same plan, same cuts, text and pauses; only the length source changes: every phrase is given ``l1_length.seconds_for`` seconds
#        (``l1`` on the row, computed inside the job from the prompt's own rate and the voice's calibration clips)
#   Fj   Tamil only, reference: Pj with the study's fixed floor (p75), the floor arm the study confirmed in Hindi and rejected for Tamil
# Calibration clips (``design.calibration``: eight development controls, no fact) give each voice's own articulation rate, as for the study's ceilings.
L1_SET = "v19"


def phrase_classes(h, rows: list[dict]) -> list[tuple[str, ...]]:
    """Content classes of each phrase of a plan, from the tagger's reading of its tokens (``Token.typ``: AMT, DATE, TIME, NUM, PCT, ID)."""
    ws = h.words()
    return [L1.normalise_classes(h.tokens[ws[n]].typ for n in range(row["words"][0], row["words"][1] + 1) if h.tokens[ws[n]].typ) for row in rows]


def l1_requests(d: str, cases: list[dict], voices: tuple[str, ...], reps: int = GOAL_REPS, lang: str = "hi") -> list[dict]:
    out = []
    for voice in voices:
        out += D.calibration(d, lang, voice)
    for case in cases:
        h = C.handoff(case)
        fixed = D.carried_plan(h, lang)
        lengths = [L1.row_with_l1(r, c, lang) for r, c in zip(fixed, phrase_classes(h, fixed))]
        floored = D.segments(h, ("major", "minor"), "joined", floor_rate=D.NATIVE_RATE[lang]["p75"]) if lang == "ta" else None
        for voice in voices:
            for rep in range(reps):
                rows = [with_cuts(D.reply(d, case, "A", "current", voice, rep, h), None),
                        with_cuts(D.reply(d, case, "F", "joined", voice, rep, h, segments=fixed), fixed),
                        with_cuts(D.reply(d, case, "L", "joined", voice, rep, h, segments=lengths), fixed)]
                if floored:
                    rows.append(with_cuts(D.reply(d, case, "Fj", "joined", voice, rep, h, segments=floored), floored))
                for r in D.whole_if_single(rows):
                    if r["arm"] == "L" and not r["segments"]:                 # a plan of one phrase is the whole reply's call: its length source goes with it
                        r["l1"] = lengths[0]["l1"]
                    out.append(dict(r, planned_cuts=r["planned_cuts"] if r["segments"] else []))
    return out


def l1(lang: str) -> list[dict]:
    limit = int(os.environ.get("L1_LIMIT") or 0)                   # a smoke run: the first N replies only, one seed (another digest, another run folder)
    cases = D._cases(f"{lang}_{L1_SET}")[:limit or None]
    return l1_requests(f"l1_{lang}_v1", cases, goal_voices(lang), int(os.environ.get("L1_REPS") or GOAL_REPS), lang)


D.EXTENSIONS.update(l1_hi_v1=lambda: l1("hi"), l1_ta_v1=lambda: l1("ta"))


# ------------------------------------------------------------------------------------------------------ size estimate
# Per generate call: seconds = a + b * (seconds of audio the call makes), fitted on the A1 Hindi run (a1_hi_01: 60 replies, one call each):
# Part 2 speaker 0.72 + 0.044 s, the slow development voice 0.90 + 0.032 s; audio seconds = syllables / total rate (5.9 and 3.5 syllables/s
# for the two, pauses included). Held-out slow voices take the slow fit at the study's own free-reply rate x 0.85. Everything else the job
# does (align, recogniser, pitch) costs about 1.2 s per clip (A1: ~17 min for 874 clips) and the model load + bind about 5 min.
GEN_FIT = {"fast": (0.72, 0.044), "slow": (0.90, 0.032)}
FAST_RATE, STAGES_PER_CLIP_S, LOAD_S = 5.9, 1.2, 300


def estimate(rows: list[dict]) -> dict:
    """{arm: calls, generated clips, est. generation s} and the job's est. wall seconds for a request table (clips that are another's
    clip (``same_as``) are not generated)."""
    from frontend.handoff import backend as B
    per, clips = {}, 0
    for r in rows:
        if r["kind"] != "reply" or r.get("same_as"):
            continue
        clips += 1
        part2 = r["voice"].startswith("member_k_pvcmix")
        a, b = GEN_FIT["fast" if part2 else "slow"]
        rate = FAST_RATE if part2 else D.VOICE_RATE[r["voice"]] * 0.85
        calls = r["segments"] or [{"text": r["text"]}]
        row = per.setdefault(r["arm"], {"calls": 0, "clips": 0, "gen_s": 0.0})
        row["clips"] += 1
        for seg in calls:
            syl = sum(B.syllables(w) for w in seg["text"].split())
            row["calls"] += 1
            row["gen_s"] += a + b * syl / rate
    gen = sum(v["gen_s"] for v in per.values())
    for v in per.values():
        v["gen_s"], v["calls_per_clip"] = round(v["gen_s"]), round(v["calls"] / max(v["clips"], 1), 2)
    wall = LOAD_S + gen + STAGES_PER_CLIP_S * clips
    return {"arms": per, "generated_clips": clips, "tts_hours": round(gen / 3600, 2), "wall_hours": round(wall / 3600, 2), "suggested_walltime_hours": round(wall * 1.4 / 3600, 1)}


# -------------------------------------------------------------------------------------------------------------------- A4
# A4 (README "A4. Router"): the first 30 replies of the v5-refrozen A1 sets (``cases_<lang>_a1.jsonl``: fact + control, file order), one seed, per voice two arms:
#   F   the fast path: the plan the language carries (``design.carried_plan``: Hindi Fj, Tamil Pj), the voice's prompt as served
#   S   the slow path: the study's HtW331 (``design.slowfix_arms``: the same plan under the tightened prompt, held silences, pushes 3 / 3 / 1), renamed S
# Voices: development (Part 2 speaker, the study's development slow voice, the FLEURS control), held out (the study's three held-out slow voices, the router
# pool's registered voices ``a4_voices`` / ``A4_VOICES``). The calibration clips S needs (``design.calibration``, plain and tightened prompt) come first, per voice.
# Every request records ``planned_cuts`` (the plan's own cuts) so an unplanned pause can be told from a planned one (``a4_rule``).
from eval.experiments.prosody_goal import a4_voices as _AV

_AV.install()                            # design.voices() = the study's + the router pool's (A4_VOICES), whichever process imports this module first
A4_REPLIES = 30
A4_RATE_GUESS = 4.5                      # est. only: a router voice's own rate (syllables/s) for ``estimate``; the table never uses it


def a4_voices(lang: str) -> tuple[str, ...]:
    AV = _AV
    sets = AV.voice_sets(lang)
    if not AV.router_voices(lang):
        raise FileNotFoundError("A4_VOICES=<$W/prosody_goal/voices/voices.json> (a4_voices build: the router pool's registered voice prompts) is required")
    return tuple(sets["dev"] + sets["held_out"])


def a4_cases(lang: str) -> list[dict]:
    limit = int(os.environ.get("A4_LIMIT") or A4_REPLIES)              # a smoke run: the first N replies only (another digest, another run folder)
    return [c for c in D._cases(f"{lang}_a1") if c["kind"] in ("fact", "control")][:limit]


def a4_requests(d: str, cases: list[dict], voices: tuple[str, ...], lang: str, reps: int = 1) -> list[dict]:
    out = []
    for voice in voices:
        out += D.calibration(d, lang, voice) + D.calibration(d, lang, voice, D.TIGHT)
    for case in cases:
        h = C.handoff(case)
        plan_ = D.carried_plan(h, lang)
        for voice in voices:
            for rep in range(reps):
                slow = next(r for r in D.slowfix_arms(d, case, h, voice, rep, ("HtW331",)) if r["arm"] == "HtW331")
                slow = with_cuts(dict(slow, arm="S", id=slow["id"].replace(".HtW331.", ".S.", 1)), plan_)
                fast = with_cuts(D.reply(d, case, "F", "joined", voice, rep, h, segments=plan_), plan_)
                out += [dict(r, planned_cuts=r["planned_cuts"] if r["segments"] else []) for r in D.whole_if_single([fast])]
                out.append(dict(slow, planned_cuts=slow["planned_cuts"] if slow["segments"] else []))
    return out


def a4(lang: str) -> list[dict]:
    voices = a4_voices(lang)
    for v in voices:
        D.VOICE_RATE.setdefault(v, A4_RATE_GUESS)
    return a4_requests(f"a4_{lang}_v1", a4_cases(lang), voices, lang)


D.EXTENSIONS.update(a4_ta_v1=lambda: a4("ta"), a4_hi_v1=lambda: a4("hi"))


# Measured cost per call in the study's served runs (prosody_*_served_replicate_01, 270 clips per arm on v16 with ~4.4 phrases) and the A1 runs (one call,
# ~1.06 s hi / 1.14 s ta): seconds of generation per clip: phrase-by-phrase carried plan 4.34 s hi (Ft) / 4.82 s ta (Pt) for 4.4 / 4.5 calls; HtW331 2.67 hi / 3.23 ta
# for the same calls (its phrases share one call's grid); a calibration clip 1.07 / 1.15 s. Per clip the rest of the job (align, recogniser, pitch) ~1.2 s.
A4_COST = {"hi": {"f_call": 0.99, "s_call": 0.61, "cal": 1.07, "one": 1.06}, "ta": {"f_call": 1.07, "s_call": 0.72, "cal": 1.15, "one": 1.14}}


def a4_estimate(rows: list[dict], lang: str) -> dict:
    """Seconds of GPU for an A4 table from the measured per-call costs above (generation + the job's other stages + load)."""
    c, gen, clips = A4_COST[lang], 0.0, 0
    for r in rows:
        if r["kind"] == "calibration":
            gen += c["cal"]
        elif r["kind"] == "reply" and not r.get("same_as"):
            n = len(r["segments"]) if r["segments"] else 1
            gen += c["one"] if n == 1 else n * (c["s_call"] if r["arm"] == "S" else c["f_call"])
        clips += r["kind"] in ("calibration", "reply")
    wall = LOAD_S + gen + STAGES_PER_CLIP_S * clips
    return {"clips": clips, "generation_s": round(gen), "wall_hours": round(wall / 3600, 2), "suggested_walltime_hours": round(wall * 1.4 / 3600, 1),
                "gpu_hours_billed": round(wall * 1.4 / 3600, 1)}


# -------------------------------------------------------------------------------------------------------------------- S5
# S5 (README "S5 confirmation", Amendment S5-1): the replies of ``cases_<lang>_v17`` (30: 16 fact, 6 control, 8 medium), the Part 2 speaker and the study's three
# held-out slow voices, three seeds (``design.seed_for``). Three arms (ids ``<case>.<A|B|C1>.<voice>.r<rep>``; ``note`` names what the arm is):
#   A    the current handoff, one call
#   B    the study's best arrangement of the voice's class, built by the study's own helpers (``design.grid_arms`` / ``design.slowfix_arms``):
#        fast voice (Part 2 speaker)  hi S4X42p (sentence architecture, held silences)     ta Pj (the carried plan, phrase by phrase)
#        slow voices                  hi StW331pkc (HtW331 one call per sentence, carry, served floor on codes)     ta HtW331
#   C1   one candidate per language: hi PP (P's plan on the same words as R, the Hindi carried plan: P6's request, for every voice);
#        ta SPEED (B's request with speed 1.1 for a slow voice, 0.9 for the Part 2 speaker: every phrase's ``scale`` is 1 / speed, a whole call's ``speed``)
# The calibration clips the arrangements need come first per voice (``design.calibration``: plain for a grid arm's own pause; under the tightened prompt for the slow
# arrangements). Every request records ``planned_cuts`` (the boundary indices its plan cuts at), so an unplanned pause can be told from a planned one (``s5_rule``).
S5_SET = "v17"
S5_ARMS = ("A", "B", "C1")
S5_PATH = {"hi": {"fast": "S4X42p", "slow": "StW331pkc", "C1": "PP"}, "ta": {"fast": "Pj", "slow": "HtW331", "C1": "SPEED"}}
S5_SPEED = {"fast": 0.9, "slow": 1.1}


def s5_class(voice: str) -> str:
    return "fast" if voice.startswith("member_k_pvcmix") else "slow"


def s5_voices(lang: str) -> tuple[str, ...]:
    return goal_voices(lang)


def s5_cases(lang: str) -> list[dict]:
    """The 30 replies; ``S5_LIMIT=N`` (a smoke): N replies taken round-robin over the kinds (fact, medium, control), so a smoke reaches every path."""
    cases = D._cases(f"{lang}_{S5_SET}")
    limit = int(os.environ.get("S5_LIMIT") or 0)
    if not limit:
        return cases
    by = {k: [c for c in cases if c["kind"] == k] for k in ("fact", "medium", "control")}
    out = []
    while len(out) < limit and any(by.values()):
        for k in by:  # noqa: PLC0206 - mutates the lists, not the dict
            if by[k] and len(out) < limit:
                out.append(by[k].pop(0))
    return out


def s5_cuts(row: dict) -> dict:
    return dict(row, planned_cuts=PP.planned_cuts(row["segments"]) if row["segments"] else [])


def s5_named(row: dict, arm: str, path: str) -> dict:
    """The study's request under this table's arm name (``note`` keeps the study's name; nothing else changes)."""
    return dict(row, id=row["id"].replace(f".{row['arm']}.", f".{arm}.", 1), arm=arm, note=path)


def s5_a(d: str, case: dict, h, voice: str, rep: int) -> dict:
    return s5_cuts(D.reply(d, case, "A", "current", voice, rep, h))


def s5_b(d: str, case: dict, h, voice: str, rep: int, lang: str) -> dict:
    """The study's own request for the voice's class (its builders, not a copy)."""
    path = S5_PATH[lang][s5_class(voice)]
    if s5_class(voice) == "slow":
        rows = D.slowfix_arms(d, case, h, voice, rep, (path,))
    else:
        rows = D.grid_arms(d, case, h, voice, rep, (path,) if path in D.GRID else ())
    return s5_cuts(s5_named(next(r for r in rows if r["arm"] == path), "B", path))


def s5_speed(row: dict, speed: float) -> dict:
    """``row`` made ``speed`` times faster and nothing else: a phrase plan's every ``scale`` divided by it (the generator's ``speed`` = 1 / scale), a whole call's ``speed``."""
    if row["segments"]:
        return dict(row, segments=[dict(s, scale=round(s["scale"] / speed, 6)) for s in row["segments"]])
    return dict(row, speed=speed)


def s5_c1(d: str, case: dict, h, voice: str, rep: int, lang: str, per: dict | None, b: dict) -> dict:
    path = S5_PATH[lang]["C1"]
    if path == "SPEED":
        return s5_named(s5_speed(b, S5_SPEED[s5_class(voice)]), "C1", path)
    plan = PP.p_plan(h, per or {}, floor_rate=D.NATIVE_RATE[lang]["p75"])               # P6's PP: the rule's plan with P's cuts and silences
    row = D.whole_if_single([D.reply(d, case, "PP", "joined", voice, rep, h, segments=plan)])[0]
    return s5_cuts(s5_named(row, "C1", path))


def s5_requests(d: str, cases: list[dict], voices: tuple[str, ...], lang: str, per_case: dict | None = None, reps: int = GOAL_REPS) -> list[dict]:
    out = []
    for voice in voices:
        if s5_class(voice) == "slow":
            out += D.calibration(d, lang, voice) + D.calibration(d, lang, voice, D.TIGHT)
        elif lang == "hi":                                                          # S4X42p's held silences are the voice's own pause
            out += D.calibration(d, lang, voice)
    for case in cases:
        h = C.handoff(case)
        per = (per_case or {}).get(case["id"])
        if S5_PATH[lang]["C1"] == "PP" and per is None and len(h.words()) > 1:
            raise KeyError(f"{case['id']}: no P output (p_infer was not run on set {case['_set']})")
        for voice in voices:
            for rep in range(reps):
                b = s5_b(d, case, h, voice, rep, lang)
                out += [s5_a(d, case, h, voice, rep), b, s5_c1(d, case, h, voice, rep, lang, per, b)]
    return out


def s5(lang: str) -> list[dict]:
    per = PP.load_pauses(p_pauses_spec()) if S5_PATH[lang]["C1"] == "PP" else None
    reps = 1 if os.environ.get("S5_LIMIT") else GOAL_REPS                            # a smoke: one seed
    return s5_requests(f"s5_{lang}_v1", s5_cases(lang), s5_voices(lang), lang, per, reps)


D.EXTENSIONS.update(s5_hi_v1=lambda: s5("hi"), s5_ta_v1=lambda: s5("ta"))

# Cost per call measured in the cluster runs (outputs/prosody_goal/runs): a one-call reply 1.2-2.0 s; a phrase-by-phrase plan 0.95-1.1 s per phrase (p6_hi_01: R 4.23-4.55 s for 4.5
# phrases, PP 6.95-7.23 s for 7.4; l1_ta_01: Fj 4.2-4.75 s for 4.4); the slow arrangement one grid per reply 0.7-0.85 s per phrase (a4_hi_01 / a4_ta_01: S 1.5-2.0 s for 2.1
# phrases); a calibration clip 1.0-1.15 s. S4X42p (one call per sentence) has no run of its own: priced as the slow arrangement per phrase plus 0.35 s per call, a guess.
S5_COST = {"hi": {"phrase": 0.99, "grid": 0.61, "sentence_extra": 0.35, "cal": 1.07, "one": 1.35}, "ta": {"phrase": 1.07, "grid": 0.72, "sentence_extra": 0.35, "cal": 1.15, "one": 1.7}}


def s5_estimate(rows: list[dict], lang: str) -> dict:
    c, gen, clips, per = S5_COST[lang], 0.0, 0, {}
    for r in rows:
        if r["kind"] == "calibration":
            gen += c["cal"]
            clips += 1
            continue
        if r["kind"] != "reply" or r.get("same_as"):
            continue
        n = len(r["segments"]) if r["segments"] else 1
        sentences = r["grid"]["mode"] == "sentences" if r.get("grid") else False
        if n == 1:
            s = c["one"]
        elif r.get("grid"):
            s = n * c["grid"] + (c["sentence_extra"] * max(1, n // 2) if sentences else 0)
        else:
            s = n * c["phrase"]
        gen += s
        clips += 1
        row = per.setdefault(r["arm"], {"clips": 0, "gen_s": 0.0})
        row["clips"] += 1
        row["gen_s"] += s
    for v in per.values():
        v["gen_s"] = round(v["gen_s"])
    wall = LOAD_S + gen + STAGES_PER_CLIP_S * clips
    return {"arms": per, "clips": clips, "generation_s": round(gen), "wall_hours": round(wall / 3600, 2), "suggested_walltime_hours": round(wall * 1.4 / 3600, 1)}


# ------------------------------------------------------------------------------------------------------------ N1-N4
# The next block's probes (README "Next block (29 Nov 2026)", Amendment N-1). Exploratory: one seed (rep 0), the study's earlier sets v5-v14 (v1-v4 where v5-v14 hold too few) as
# v5 copies ``cases_<lang>_n1..n4`` (``refreeze n``), never v15 or later. Every request records ``planned_cuts``. Ids: ``<case>.<arm>.<voice>.r0``; the seed is the (case, voice, rep) one,
# so the arms of a cell share it. B is the study's best arrangement of the voice's class (``s5_b``'s builders): fast voice hi S4X42p, ta Pj.
#   n1_<lang>_v1   Part 2 speaker. Question replies: A (as is), B, Aqq (A with the final ``?`` doubled), Anoq (A with the final ``?`` left off); their statement twins
#                  (``n_ops.statement_twin``: the same words, final ``?`` written ``.``): A and B. Measure: question contour, question minus twin (``n_report``).
#   n2_<lang>_v1   Part 2 speaker, on B. B (as is); B_dbl (a spelled code's doubled digit read ``double <digit>``: ``n_ops.double_reading``, word count and boundaries unchanged,
#                  ``align_words`` carries the new words); Tamil B_split (every long compound number word, 15 characters or more, written as its two component number words,
#                  same value: ``n_ops.split_text``; a word is added, so ``align_origin`` maps each aligned word to the case word it comes from).
#   n3_ta_v1       Part 2 speaker and the study's Tamil development slow voice: the phrase plan Pj under both voices (so only the plan changes): Pj (as is), Pj_min3 (phrases
#                  of fewer than 3 words merged into the next, ``n_ops.merge_short``), Pj_major (cut only at sentence marks).
#   n4_<lang>_v1   B with the Part 2 prompt as served (``member_k_pvcmix_<lang>``) against B with the enrollment-only prompt (``member_k_zeroshot``): both are fast-class voices. 30 fact replies
#                  and 6 messages (medium).
from eval.experiments.prosody_goal import n_ops as N

N_VOICE_ZEROSHOT = "member_k_zeroshot"
N1_ARMS, N2_ARMS, N3_ARMS = ("A", "B", "Aqq", "Anoq"), ("B", "B_dbl", "B_split"), ("Pj", "Pj_min3", "Pj_major")


def n_cases(lang: str, tag: str) -> list[dict]:
    """The reply set of a probe; ``N_LIMIT=N`` (a smoke): the first N rows (n1: whole question + twin pairs; n2: doubled-code and long-compound replies alternately)."""
    cases = D._cases(f"{lang}_{tag}")
    limit = int(os.environ.get("N_LIMIT") or 0)
    if not limit:
        return cases
    if tag == "n2":
        dbl = [c for c in cases if N.doubled_digit_pairs(C.handoff(c))]
        rest = [c for c in cases if c not in dbl]
        cases = [c for pair in zip(dbl, rest) for c in pair] + dbl[len(rest):] + rest[len(dbl):]
    return cases[:limit]


def n_b(d: str, case: dict, h, voice: str, rep: int, lang: str, cls: str | None = None, arm: str = "B") -> dict:
    """The study's arrangement of the voice's class as arm ``arm`` (``cls`` fast / slow; default ``s5_class`` of the voice)."""
    cls = cls or s5_class(voice)
    path = S5_PATH[lang][cls]
    rows = D.slowfix_arms(d, case, h, voice, rep, (path,)) if cls == "slow" else D.grid_arms(d, case, h, voice, rep, (path,) if path in D.GRID else ())
    return s5_cuts(s5_named(next(r for r in rows if r["arm"] == path), arm, path))


def n_calibration(d: str, lang: str, voices: tuple[str, ...]) -> list[dict]:
    """Hindi's S4X42p holds each voice's own pause: its calibration clips come first (Tamil Pj has no holds)."""
    return [r for v in voices for r in D.calibration(d, lang, v)] if lang == "hi" else []


# ---- N1
def n1_requests(d: str, cases: list[dict], voice: str, lang: str, rep: int = 0) -> list[dict]:
    out = n_calibration(d, lang, (voice,))
    for case in cases:
        h = C.handoff(case)
        out += [s5_a(d, case, h, voice, rep), n_b(d, case, h, voice, rep, lang, "fast")]
        if case["final"] == "question":
            for arm in ("Aqq", "Anoq"):
                out.append(s5_cuts(D.reply(d, case, arm, "current", voice, rep, h, text=N.question_text(h.text("current"), arm))))
    return out


# ---- N2
def n2_requests(d: str, cases: list[dict], voice: str, lang: str, rep: int = 0) -> list[dict]:
    out = n_calibration(d, lang, (voice,))
    for case in cases:
        h = C.handoff(case)
        base = n_b(d, case, h, voice, rep, lang, "fast")
        out.append(base)
        if N.doubled_digit_pairs(h):
            h2 = N.double_reading(h)
            out.append(dict(n_b(d, case, h2, voice, rep, lang, "fast", "B_dbl"), align_words=spoken_words(h2)))
        words = spoken_words(h)
        if lang == "ta" and N.long_compounds(words):
            text, done = N.split_text(base["text"])
            segments = [dict(s, text=N.split_text(s["text"])[0]) for s in base["segments"]] if base["segments"] else None
            aligned, origin = N.split_words(words)
            out.append(dict(base, id=base["id"].replace(".B.", ".B_split.", 1), arm="B_split", text=text, segments=segments, align_words=aligned,
                            align_origin=origin, split=done))
    return out


# ---- N3
def n3_requests(d: str, cases: list[dict], voices: tuple[str, ...], rep: int = 0) -> list[dict]:
    out = []
    for case in cases:
        h = C.handoff(case)
        plans = {"Pj": D.carried_plan(h, "ta")}
        plans["Pj_min3"] = N.merge_short(plans["Pj"], 3)
        plans["Pj_major"] = D.segments(h, ("major",), "joined")
        for voice in voices:
            rows = [with_cuts(D.reply(d, case, arm, "joined", voice, rep, h, segments=plan), plan) for arm, plan in plans.items()]
            out += [dict(r, planned_cuts=r["planned_cuts"] if r["segments"] else []) for r in D.whole_if_single(rows)]
    return out


# ---- N4
def n4_requests(d: str, cases: list[dict], voices: tuple[str, ...], lang: str, rep: int = 0) -> list[dict]:
    out = n_calibration(d, lang, voices)
    for case in cases:
        h = C.handoff(case)
        out += [n_b(d, case, h, voice, rep, lang, "fast") for voice in voices]
    return out


def n_voices(probe: str, lang: str) -> tuple[str, ...]:
    return (D.PART2_VOICE[lang], N_VOICE_ZEROSHOT) if probe == "n4" else (D.PART2_VOICE[lang], D.PROMPT_PILOT[lang][0]) if probe == "n3" else (D.PART2_VOICE[lang],)


def n_table(probe: str, lang: str) -> list[dict]:
    d, cases, voices = f"{probe}_{lang}_v1", n_cases(lang, probe), n_voices(probe, lang)
    if probe == "n1":
        return n1_requests(d, cases, voices[0], lang)
    if probe == "n2":
        return n2_requests(d, cases, voices[0], lang)
    if probe == "n3":
        return n3_requests(d, cases, voices)
    return n4_requests(d, cases, voices, lang)


D.EXTENSIONS.update(n1_hi_v1=lambda: n_table("n1", "hi"), n1_ta_v1=lambda: n_table("n1", "ta"), n2_hi_v1=lambda: n_table("n2", "hi"), n2_ta_v1=lambda: n_table("n2", "ta"),
                    n3_ta_v1=lambda: n_table("n3", "ta"), n4_hi_v1=lambda: n_table("n4", "hi"), n4_ta_v1=lambda: n_table("n4", "ta"))

# Cost per call from the cluster runs (outputs/prosody_goal/runs): a one-call reply (s5_hi_01 / s5_ta_01 arm A, the sets' mix of facts and messages) hi 1.18 s fast / 1.61 s slow, ta 1.44 / 2.14;
# B fast, Hindi S4X42p 0.57 s per phrase (2.64 s for 4.6), Tamil Pj 0.99 s per phrase (4.31 s for 4.37); a Pj phrase under a slow prompt 1.1 s (l1_ta_01 Fj 4.2-4.75 s for 4.4 phrases);
# a calibration clip 1.07 s hi. Per clip the rest of the job (align, recogniser, pitch) ~1.2 s, the model load + bind ~5 min (``LOAD_S``).
N_COST = {"hi": {"one_fast": 1.18, "one_slow": 1.61, "phrase_fast": 0.57, "phrase_slow": 1.1, "cal": 1.07}, "ta": {"one_fast": 1.44, "one_slow": 2.14, "phrase_fast": 0.99, "phrase_slow": 1.1, "cal": 1.15}}


def n_estimate(rows: list[dict], lang: str) -> dict:
    """Seconds of one A100 for an N table from the measured costs above (generation + the job's other stages + load); ``same_as`` clips are not generated."""
    c, gen, clips, per = N_COST[lang], 0.0, 0, {}
    for r in rows:
        if r["kind"] == "calibration":
            gen += c["cal"]
            clips += 1
            continue
        if r["kind"] != "reply" or r.get("same_as"):
            continue
        slow = not (r["voice"].startswith("member_k"))
        n = len(r["segments"]) if r["segments"] else 1
        s = c["one_slow" if slow else "one_fast"] if n == 1 else n * c["phrase_slow" if slow else "phrase_fast"]
        gen += s
        clips += 1
        row = per.setdefault(r["arm"], {"clips": 0, "gen_s": 0.0})
        row["clips"] += 1
        row["gen_s"] += s
    for v in per.values():
        v["gen_s"] = round(v["gen_s"])
    wall = LOAD_S + gen + STAGES_PER_CLIP_S * clips
    return {"arms": per, "clips": clips, "generation_s": round(gen), "wall_hours": round(wall / 3600, 2), "suggested_walltime_hours": round(wall * 1.4 / 3600, 1)}


# ----------------------------------------------------------------------------------------------------------- lookup
def build_etl(xlit_dir: str, out: Path, device: str | None = None) -> dict[str, str]:
    """IndicXlit top-1 (``Transliterator.name``, what ``build_frontend`` hands the renderer) for every plain English word of
    the Tamil A1 replies. Needs torch and the IndicXlit release; run inside an allocation."""
    from frontend.common.xlit_rerank import Transliterator
    tl = Transliterator(xlit_dir, mlm=None, device=device)
    words = sorted({h.tokens[i].core.lower() for case in D._cases("ta_a1") for h in [C.handoff(case)] for i in english_words(h)})
    lookup = {w: tl.name(w, "ta") for w in words}
    out.write_text(json.dumps(lookup, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(lookup)} English words -> {out}; {sum(1 for v in lookup.values() if re.search('[஀-௿]', v))} in Tamil letters")
    return lookup


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["etl", "size"])
    p.add_argument("--table", help="size: the table to estimate (p6_hi_v1, l2_hi_v1, a1_hi_v1, s5_hi_v1, s5_ta_v1, n1..n4_<lang>_v1)")
    p.add_argument("--xlit-dir")
    p.add_argument("--out", type=Path, default=etl_path())
    p.add_argument("--device")
    a = p.parse_args()
    if a.command == "size":
        rows = D.table(a.table)
        est = s5_estimate if a.table.startswith("s5_") else n_estimate if re.match(r"n\d_", a.table) else None
        print(json.dumps(est(rows, a.table.split("_")[1]) if est else estimate(rows), indent=1))
    else:
        build_etl(a.xlit_dir or sys.exit("--xlit-dir is required"), a.out, a.device)
