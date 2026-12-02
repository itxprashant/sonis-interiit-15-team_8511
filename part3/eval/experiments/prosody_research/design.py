"""The frozen request tables: which words, voice, seed and generator setting every clip of a run gets.

    python -m eval.experiments.prosody_research.design diag_ta_v1          # prints the table's size and digest

A request is one clip. ``kind``:
  reply      a whole reply under one arm (``text`` or ``segments``), one voice, one seed
  piece      part of a reply generated on its own, used only to assemble clips with known boundaries
  composite  two pieces cut to their speech and joined with a known silence (no synthesis)

Arms change one thing at a time against arm A, with the same spoken letters in the same order:
  A        the current plain handoff (``Frontend.speak``) with the generator's defaults
  B        boundary marks removed (negative control)
  C        what the source had where the handoff lost it: glued endings, opening marks, line breaks
  J        as C, with endings written straight onto the stem
  *_nc     the generator's own chunking switched off (only meaningful for the two over-length replies)
  A_d085, A_d115   arm A with 0.85x / 1.15x of the frames the generator would choose (a probe of the length rule)
  At, Pt, Ft       an arm under the voice's prompt with its own pauses cut short; Am: arm A with At's seconds (fourth pilot)
  S1, H1, H2, L1   the carried plan inside the generator's own grid (sixth stage; ``infill``): nothing filled, the planned
                   silences held (H2: short holds), or phrase by phrase with everything so far held
  H3, H4, H5, L0, L3   the same with holds made of the model's own pause (H3, H4 short, L3), with the codec's silence code
                   barred outside the holds (H5), or with no hold at all between the phrases (L0)
Arm A is also generated with the speaker's enrollment alone (``member_k_zeroshot``, the Part 2 fallback tier): the same
words and settings under another prompt, so a prompt effect is not mistaken for a text effect.

One seed per (case, voice, repeat) is shared by every arm; repeat 0 is the primary comparison, later repeats are
reported separately as seed variation. Two requests with the same voice, seed, text and settings are one clip:
the later one carries ``same_as`` and is never counted as independent evidence.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import sys
from pathlib import Path

from frontend.handoff import backend, delivery
from frontend.handoff.sidecar import Handoff

from eval.experiments.prosody_research import cases as C

HERE = Path(__file__).parent
TEXT_ARMS = {"A": "current", "B": "bare", "C": "source", "J": "joined"}
NO_CHUNK = {"audio_chunk_threshold": 1e9}


def voices() -> dict:
    return json.loads((HERE / "voices.json").read_text(encoding="utf-8"))["voices"]


def seed_for(case_id: str, voice: str, rep: int, tag: str = "") -> int:
    return int(hashlib.sha1(f"4|prosody|{case_id}|{voice}|r{rep}{tag}".encode()).hexdigest()[:8], 16)


TIGHT = "tight"            # a prompt with its own pauses cut short (``acoustics.tighten``), made inside the job
SOFT = "tight25"           # the ninth stage's sixth line: the same with the pauses cut to 0.25 s instead of 0.10 s
EDIT_CAP_S = {TIGHT: 0.100, SOFT: 0.250}


def prompt_key(voice: str, edit: str | None = None) -> str:
    """The name of a voice's prompt as served (``voice``) or edited (``voice+tight``)."""
    return f"{voice}+{edit}" if edit else voice


def reply(design, case, arm, policy, voice, rep, h: Handoff, gen=None, speed=None, text=None, segments=None, note="",
          extra_seconds=None, match_segments=None, min_seconds=None, max_seconds=None, max_rate=None, syllables=None,
          prompt_edit=None, match_prompt=None, grid=None):
    """``segments``: a phrase plan [{text, scale, pause_after_s}] generated phrase by phrase. ``extra_seconds``: a whole
    reply given the generator's estimate plus this. ``match_segments``: a whole reply given exactly the length of
    that phrase plan (the same time, no structure). ``min_seconds`` / ``max_seconds``: bounds on a whole-reply call;
    ``max_rate="voice"`` with ``syllables``: a ceiling at the voice's own rate, measured in the job.
    ``prompt_edit="tight"``: generated under the voice's prompt with its pauses cut short (same voice, same seed).
    ``match_prompt="tight"``: a whole reply under the prompt as served, given exactly the seconds that edited prompt
    would give it (the same time, no prompt change). ``grid``: with ``segments``, the plan is laid out in the
    generator's own token grid (``infill``: ``mode`` plain / hold / left, ``hold`` full / short)."""
    return {"id": f"{case['id']}.{arm}.{voice}.r{rep}", "design": design, "kind": "reply", "case": case["id"], "cases": case["_set"],
                "arm": arm, "policy": policy, "voice": voice, "language": voices()[voice]["language"] or case["pair"][:2], "rep": rep,
                "seed": seed_for(case["id"], voice, rep), "text": h.text(policy) if text is None else text,
                "gen": dict(gen or {}), "speed": speed, "segments": segments, "extra_seconds": extra_seconds, "match_segments": match_segments,
                "min_seconds": min_seconds, "max_seconds": max_seconds, "max_rate": max_rate, "syllables": syllables,
                "prompt_edit": prompt_edit, "match_prompt": match_prompt, "grid": grid, "note": note}


def _cases(name, kinds=None, ids=None):
    out = []
    for c in C.load(name):
        if (kinds is None or c["kind"] in kinds) and (ids is None or c["id"] in ids):
            out.append(dict(c, _set=name))
    return out


def text_arms(design, case, h, voice, rep, arms=TEXT_ARMS, suffix="", gen=None):
    return [reply(design, case, arm + suffix, policy, voice, rep, h, gen=gen) for arm, policy in arms.items()]


def validation(design, case, h: Handoff, voice, gaps=(0.0, 0.15, 0.40), per_class=1, min_side=3):
    """Pieces and composites that give clips with known word boundaries: the reply is cut at one boundary of each kind
    (script switch, edge of a protected group, inside a group, glued ending), both sides are generated on their own
    and joined with a known silence."""
    ws, picked, out = h.words(), {}, []
    for b in h.boundaries():
        left_words, right_words = b.index + 1, len(ws) - b.index - 1
        if left_words < min_side or right_words < min_side or b.mark != "none":
            continue
        kind = "glued" if b.glued else "in_group" if b.in_group else "group_edge" if b.group_edge else "switch" if b.switch else "plain"
        if len(picked.setdefault(kind, [])) < per_class:
            picked[kind].append(b)
    for kind, bs in sorted(picked.items()):
        for b in bs:
            ids = {}
            for side, toks in (("L", h.tokens[:b.left + 1]), ("R", h.tokens[b.right:])):
                pid = f"piece.{case['id']}.b{b.index}.{side}.{voice}"
                ids[side] = pid
                out.append({"id": pid, "design": design, "kind": "piece", "case": case["id"], "cases": case["_set"], "arm": "piece", "policy": "current",
                                "voice": voice, "language": voices()[voice]["language"], "rep": 0, "boundary": b.index, "side": side,
                                "seed": seed_for(case["id"], voice, 0, f"|b{b.index}{side}"), "text": " ".join(t.text for t in toks),
                                "gen": {}, "speed": None, "segments": None, "note": kind})
            for gap in gaps:
                out.append({"id": f"val.{case['id']}.b{b.index}.g{int(round(gap * 1000)):03d}.{voice}", "design": design, "kind": "composite",  # noqa: RUF046 - kept as written, the value may be a numpy scalar
                                "case": case["id"], "cases": case["_set"], "arm": "composite", "voice": voice, "language": voices()[voice]["language"],
                                "boundary": b.index, "boundary_kind": kind, "gap_s": gap, "left": ids["L"], "right": ids["R"]})
    return out


def smoke_v1(d="smoke_v1"):
    """Does everything run, and does the instrumented path give the generator's own samples?"""
    out = []
    for case in _cases("ta_v1", ids={"ta01", "ta06"}):
        h = C.handoff(case)
        for voice in ("member_k_pvcmix_ta", "fleurs_ta"):
            out += text_arms(d, case, h, voice, 0, arms={"A": "current", "C": "source"})
    for case in _cases("ta_v1", ids={"ta_long1"}):
        h = C.handoff(case)
        out += text_arms(d, case, h, "member_k_pvcmix_ta", 0, arms={"A": "current"})
        out += text_arms(d, case, h, "member_k_pvcmix_ta", 0, arms={"A": "current"}, suffix="_nc", gen=NO_CHUNK)
    for case in _cases("ta_v1", ids={"ta06"}):
        out += validation(d, case, C.handoff(case), "member_k_pvcmix_ta", gaps=(0.0, 0.40))
    return out


def smoke_v2():
    """smoke_v1 plus what it never reached: the Hindi path (voice, aligner adapter) and a question / statement pair
    for the pitch stage."""
    d = "smoke_v2"
    out = smoke_v1(d)
    for case in _cases("hi_v1", ids={"hi01"}):
        h = C.handoff(case)
        for voice in ("member_k_pvcmix_hi", "fleurs_hi"):
            out += text_arms(d, case, h, voice, 0, arms={"A": "current"})
        out += validation(d, case, h, "member_k_pvcmix_hi", gaps=(0.0, 0.40))
    for case in _cases("ta_v1", ids={"ta04q", "ta04s"}):
        out += text_arms(d, case, C.handoff(case), "member_k_pvcmix_ta", 0, arms={"A": "current"})
    return out


def diagnosis(d, name, two, validate, tier="member_k_zeroshot"):
    out = []
    for case in _cases(name):
        h = C.handoff(case)
        for voice in two:
            for rep in range(3):
                out += text_arms(d, case, h, voice, rep)
                if case["kind"] == "long":
                    out += text_arms(d, case, h, voice, rep, arms={"A": "current", "B": "bare", "C": "source"}, suffix="_nc", gen=NO_CHUNK)
                elif case["kind"] != "medium":
                    out.append(reply(d, case, "A_d085", "current", voice, rep, h, speed=1 / 0.85))
                    out.append(reply(d, case, "A_d115", "current", voice, rep, h, speed=1 / 1.15))
        for rep in range(3):                                       # the same speaker's enrollment alone: a prompt-only contrast
            out.append(reply(d, case, "A", "current", tier, rep, h))
    for case in _cases(name, ids=validate):
        for voice in two:
            out += validation(d, case, C.handoff(case), voice)
    return out


def diag_ta_v1():
    """The Tamil diagnosis: text policy x voice x seed on every case, chunking on the over-length replies, and a
    length probe on arm A. Frozen before any of its audio existed."""
    return diagnosis("diag_ta_v1", "ta_v1", ("member_k_pvcmix_ta", "fleurs_ta"), {"ta01", "ta02", "ta03", "ta06", "ta07", "ta11"})


def diag_hi_v1():
    """The same table for Hindi-English. Hindi writes its postpositions as words, so arms C and J differ from A only
    where the source had a line break or an opening mark; everywhere else they are the same clip as A."""
    return diagnosis("diag_hi_v1", "hi_v1", ("member_k_pvcmix_hi", "fleurs_hi"), {"hi01", "hi02", "hi03", "hi06", "hi07", "hi11"})


# ------------------------------------------------------------------------------------------------------- remedy
# The plan itself lives in ``frontend.handoff.delivery`` (what a voice system would import); the request tables use it.
PAUSES, NATIVE_RATE, EDGE_S = delivery.PAUSES, delivery.NATIVE_RATE, delivery.EDGE_S


def segments(h: Handoff, cut, policy, pauses=PAUSES, min_words=2, scale=1.0, floor_rate=None, ceil_rate=None, **more):
    """A phrase plan as request rows (``delivery.phrase_rows``)."""
    return delivery.phrase_rows(h, cut, policy, pauses, min_words, scale, floor_rate, ceil_rate, **more)


def remedy_arms(d, case, h, voice, rep):
    """Whole reply against phrase plans, text policy crossed with structure, plus the same time with no structure:
      A    current text, one call (the actual handoff)
      C    source text, one call
      Pc   current text, phrase by phrase at every source mark (minor and major)
      Ps   source text, phrase by phrase at every source mark
      Qs   source text, phrase by phrase at sentence marks only
      Ms   source text, one call, given exactly the seconds Ps takes (same time, no structure)
      Rs   as Ps with 1.15x the frames in every phrase (exploratory: a slower rate inside the same structure)"""
    both, major = ("major", "minor"), ("major",)
    ps = segments(h, both, "source")
    out = [reply(d, case, "A", "current", voice, rep, h), reply(d, case, "C", "source", voice, rep, h),
           reply(d, case, "Pc", "current", voice, rep, h, segments=segments(h, both, "current")),
           reply(d, case, "Ps", "source", voice, rep, h, segments=ps),
           reply(d, case, "Qs", "source", voice, rep, h, segments=segments(h, major, "source")),
           reply(d, case, "Ms", "source", voice, rep, h, match_segments=ps),
           reply(d, case, "Rs", "source", voice, rep, h, segments=segments(h, both, "source", scale=1.15))]
    return whole_if_single(out)


def whole_if_single(rows):
    """A plan of one phrase is the whole-reply call (with that phrase's scale or floor)."""
    for r in rows:
        if r["segments"] and len(r["segments"]) == 1:
            only = r["segments"][0]
            if only["scale"] != 1.0:
                r["speed"] = 1.0 / only["scale"]
            r["min_seconds"] = only.get("min_seconds")
            r["max_seconds"] = only.get("max_seconds")
            r["max_rate"], r["syllables"] = only.get("max_rate"), only.get("syllables")
            if only.get("served_floor"):
                r["served_floor"] = True
            r["segments"] = None
            if r.get("grid"):                                       # one phrase: nothing to hold, the grid is the whole call's own
                r["grid"] = None
    return rows


def remedy2_arms(d, case, h, voice, rep):
    """The second pilot: text, structure and time, each added to the one before.
      A    current text, one call
      J    endings written onto their stems, opening marks and line breaks restored; one call (text alone)
      Pj   J's text phrase by phrase at every source mark, the generator's own frames (structure)
      Fj   Pj, and no phrase faster than three in four native read utterances (time where the rule is short)
      Gj   Pj, and no phrase faster than the median native read utterance
      Mj   J's text in one call, given exactly the seconds Fj takes (the fixed rule of the same strength)"""
    both = ("major", "minor")
    rate = NATIVE_RATE[case["pair"][:2]]
    fj = segments(h, both, "joined", floor_rate=rate["p75"])
    return whole_if_single([
        reply(d, case, "A", "current", voice, rep, h), reply(d, case, "J", "joined", voice, rep, h),
        reply(d, case, "Pj", "joined", voice, rep, h, segments=segments(h, both, "joined")),
        reply(d, case, "Fj", "joined", voice, rep, h, segments=fj),
        reply(d, case, "Gj", "joined", voice, rep, h, segments=segments(h, both, "joined", floor_rate=rate["p50"])),
        reply(d, case, "Mj", "joined", voice, rep, h, match_segments=fj)])


def remedy(d, name, voices, reps=3, kinds=("fact", "control", "medium", "long"), arms=None):
    out = []
    for case in _cases(name, kinds=set(kinds)):
        h = C.handoff(case)
        for voice in voices:
            for rep in range(reps):
                out += (arms or remedy_arms)(d, case, h, voice, rep)
    return out


def remedy_ta_v2():
    return remedy("remedy_ta_v2", "ta_v1", ("member_k_pvcmix_ta", "fleurs_ta"), arms=remedy2_arms)


def remedy_hi_v2():
    return remedy("remedy_hi_v2", "hi_v1", ("member_k_pvcmix_hi", "fleurs_hi"), arms=remedy2_arms)


def smoke_v3():
    """The phrase-plan and fixed-length paths on three replies (one with line breaks, one over-length)."""
    out = []
    for case in _cases("ta_v1", ids={"ta01", "ta08", "ta_long1"}):
        out += remedy_arms("smoke_v3", case, C.handoff(case), "member_k_pvcmix_ta", 0)
    return out


def smoke_v4():
    """The time-floor path of the second pilot on three Tamil replies and one Hindi reply."""
    out = []
    for case in _cases("ta_v1", ids={"ta05", "ta10", "ta_mid1"}):
        out += remedy2_arms("smoke_v4", case, C.handoff(case), "member_k_pvcmix_ta", 0)
    for case in _cases("hi_v1", ids={"hi10"}):
        out += remedy2_arms("smoke_v4", case, C.handoff(case), "member_k_pvcmix_hi", 0)
    return out


def remedy_ta_v1():
    """The Tamil remedy pilot on the diagnosis replies (development: the plan was designed on these)."""
    return remedy("remedy_ta_v1", "ta_v1", ("member_k_pvcmix_ta", "fleurs_ta"))


def remedy_hi_v1():
    return remedy("remedy_hi_v1", "hi_v1", ("member_k_pvcmix_hi", "fleurs_hi"))


def remedy3_arms(d, case, h, voice, rep):
    """The second pilot's six arms, and the two the confirmation adds for slow prompts:
      Bj   Fj and a ceiling: no phrase slower than three in four native read utterances (floor and ceiling together)
      Nj   J's text in one call, given exactly the seconds Bj takes (the fixed rule of the same strength)"""
    rate = NATIVE_RATE[case["pair"][:2]]
    bj = segments(h, ("major", "minor"), "joined", floor_rate=rate["p75"], ceil_rate=rate["p25"])
    return remedy2_arms(d, case, h, voice, rep) + whole_if_single([
        reply(d, case, "Bj", "joined", voice, rep, h, segments=bj), reply(d, case, "Nj", "joined", voice, rep, h, match_segments=bj)])


def confirmation(d, name, voices, new):
    """The second pilot's table plus the ceiling arms (no arm is chosen inside it) on replies and voices nothing was
    designed on, single and longer, with known-boundary clips for the voices in ``new``."""
    out = remedy(d, name, voices, arms=remedy3_arms)
    for case in _cases(name, ids=CHECK[name]):
        for voice in new:
            out += validation(d, case, C.handoff(case), voice)
    return out


CHECK = {"ta_v2": {"tb01", "tb03", "tb05"}, "hi_v2": {"hb01", "hb03", "hb05"}}


def confirm_ta_v2a():
    """The held-out replies (12 fact, 4 control, 3 of 15-25 s, 2 over-length) in the Part 2 speaker's voice and in a
    Part 2 development speaker's (enrolled in English)."""
    return confirmation("confirm_ta_v2a", "ta_v2", ("member_k_pvcmix_ta", "v3_gu_female_en_ta"), ("v3_gu_female_en_ta",))


def confirm_ta_v2b():
    """The same table in two more Part 2 development speakers' voices (one enrolled in English, one in Bengali)."""
    return confirmation("confirm_ta_v2b", "ta_v2", ("v3_gu_male_en_ta", "v3_bn_male_bn_ta"), ("v3_gu_male_en_ta", "v3_bn_male_bn_ta"))


def confirm_hi_v2a():
    return confirmation("confirm_hi_v2a", "hi_v2", ("member_k_pvcmix_hi", "v3_gu_female_en_hi"), ("v3_gu_female_en_hi",))


def confirm_hi_v2b():
    return confirmation("confirm_hi_v2b", "hi_v2", ("v3_gu_male_en_hi", "v3_bn_male_bn_hi"), ("v3_gu_male_en_hi", "v3_bn_male_bn_hi"))


def smoke_v6():
    """The ceiling path: one development reply and one 15-25 s message per language in the slow prompt the confirmation
    does not use (``v3_gu_female_gu_*``), arms A, Fj, Bj and Nj. No held-out reply and no confirmation voice."""
    out = []
    for lang in ("ta", "hi"):
        for case in _cases(f"{lang}_v1", ids={f"{lang}05", f"{lang}_mid1"}):
            out += [r for r in remedy3_arms("smoke_v6", case, C.handoff(case), f"v3_gu_female_gu_{lang}", 0) if r["arm"] in ("A", "Fj", "Bj", "Nj")]
    return out


def calibration(d, lang, voice, prompt_edit=None):
    """Clips that tell the job how fast a voice speaks when the generator is free: the development replies with no
    fact, current handoff, generator defaults, one seed. Their median articulation rate is the voice's own rate
    (``delivery.voice_rate``); a ceiling at ``"voice"`` uses it. Never a held-out reply. A grid table takes a
    voice's own pause from them (``prompt_edit``: the clips of the edited prompt, for holds used under it)."""
    out = []
    for case in _cases(f"{lang}_v1", kinds={"control"}):
        h = C.handoff(case)
        ws = h.words()
        out.append({"id": f"cal.{case['id']}.{prompt_key(voice, prompt_edit)}", "design": d, "kind": "calibration", "case": case["id"], "cases": case["_set"], "arm": "cal",
                        "policy": "current", "voice": voice, "language": voices()[voice]["language"] or lang, "rep": 0,
                        "seed": seed_for(case["id"], voice, 0, "|cal"), "text": h.text("current"), "gen": {}, "speed": None, "segments": None,
                        "syllables": sum(backend.syllables(h.tokens[i].core) for i in ws), "prompt_edit": prompt_edit, "note": "voice rate"})
    return out


def remedy4_arms(d, case, h, voice, rep):
    """The slow-prompt pilot: how tight may a ceiling be before words are lost?
      A     current text, one call
      B40   joined text, phrase by phrase, floor as Fj, ceiling 4.0 syllables/s
      B45   the same with a ceiling of 4.5 syllables/s
      Bj    the same with the ceiling the confirmation tested (the rate three in four native utterances are faster than)
      Vj    the same with the ceiling at the voice's own rate (median articulation of its calibration clips)
      Wj    joined text in one call, given exactly the seconds Vj takes (the fixed rule of the same strength)"""
    both = ("major", "minor")
    rate = NATIVE_RATE[case["pair"][:2]]
    plan_ = lambda ceil: segments(h, both, "joined", floor_rate=rate["p75"], ceil_rate=ceil)
    vj = plan_(delivery.VOICE)
    return whole_if_single([
        reply(d, case, "A", "current", voice, rep, h),
        reply(d, case, "B40", "joined", voice, rep, h, segments=plan_(4.0)), reply(d, case, "B45", "joined", voice, rep, h, segments=plan_(4.5)),
        reply(d, case, "Bj", "joined", voice, rep, h, segments=plan_(rate["p25"])),
        reply(d, case, "Vj", "joined", voice, rep, h, segments=vj), reply(d, case, "Wj", "joined", voice, rep, h, match_segments=vj)])


def slow_pilot(d, lang, slow_voices):
    """Development replies of 5 to 25 s in slow prompts the confirmation does not use, with their calibration clips."""
    out = []
    for voice in slow_voices:
        out += calibration(d, lang, voice)
    return out + remedy(d, f"{lang}_v1", slow_voices, kinds=("fact", "control", "medium"), arms=remedy4_arms)


def remedy_ta_v3():
    return slow_pilot("remedy_ta_v3", "ta", ("v3_gu_female_gu_ta",))


def remedy_hi_v3():
    return slow_pilot("remedy_hi_v3", "hi", ("v3_gu_female_gu_hi", "fleurs_hi"))


CEILINGS = {"B40": (4.0, "N40"), "B45": (4.5, "N45"), "Bj": ("p25", "Nj"), "Vj": (delivery.VOICE, "Wj")}     # arm -> (ceiling, its one-call control)
HELD_OUT_SLOW = {"ta": ("v3_gu_female_en_ta", "v3_gu_male_en_ta", "v3_bn_male_bn_ta"), "hi": ("v3_gu_female_en_hi", "v3_gu_male_en_hi", "v3_bn_male_bn_hi")}


def slow_confirmation(d, lang, arm):
    """The ceiling arm the third pilot chose, on the held-out replies of 5 to 25 s in the three held-out slow voices:
    A, the arm, and the arm's seconds in one call. Calibration clips are development replies, as in the pilot."""
    ceiling, control = CEILINGS[arm]
    out = []
    for voice in HELD_OUT_SLOW[lang]:
        out += calibration(d, lang, voice)
    for case in _cases(f"{lang}_v2", kinds={"fact", "control", "medium"}):
        h = C.handoff(case)
        rate = NATIVE_RATE[lang]
        plan_ = segments(h, ("major", "minor"), "joined", floor_rate=rate["p75"], ceil_rate=rate[ceiling] if ceiling == "p25" else ceiling)
        for voice in HELD_OUT_SLOW[lang]:
            for rep in range(3):
                out += whole_if_single([reply(d, case, "A", "current", voice, rep, h), reply(d, case, arm, "joined", voice, rep, h, segments=plan_),
                                        reply(d, case, control, "joined", voice, rep, h, match_segments=plan_)])
    return out


def smoke_v7():
    """The voice-rate path: the calibration clips of one slow voice, then one reply and one 15-25 s message with the
    arms that need the rate."""
    out = calibration("smoke_v7", "ta", "v3_gu_female_gu_ta")
    for case in _cases("ta_v1", ids={"ta05", "ta_mid1"}):
        out += [r for r in remedy4_arms("smoke_v7", case, C.handoff(case), "v3_gu_female_gu_ta", 0) if r["arm"] in ("A", "B45", "Vj", "Wj")]
    return out


# A voice's own rate: mean syllables a second between pauses of its free replies of 5 to 10 s (arm A), by alignment,
# in an earlier run of this study. Frozen here so that a table built on them never changes.
VOICE_RATE = {
    "fleurs_ta": 5.204, "fleurs_hi": 4.846,                                                    # prosody_ta_diag_01, prosody_hi_diag_01
    "v3_gu_female_gu_ta": 4.079, "v3_gu_female_gu_hi": 4.471,                                  # prosody_ta_remedy_03, prosody_hi_remedy_03
    "v3_gu_female_en_ta": 4.280, "v3_gu_male_en_ta": 4.019, "v3_bn_male_bn_ta": 5.574,            # prosody_ta_confirm_02a, prosody_ta_confirm_02d
    "v3_gu_female_en_hi": 4.287, "v3_gu_male_en_hi": 3.745, "v3_bn_male_bn_hi": 5.236}            # prosody_hi_confirm_02a, prosody_hi_confirm_02c
CARRIED = {"ta": "Pj", "hi": "Fj"}                                                         # README: what the pilots carry
SLOW_SHARE = 0.9


def carried_plan(h: Handoff, lang: str, **more):
    """The plan a language carries: phrases alone for Tamil, phrases with the floor for Hindi."""
    return segments(h, ("major", "minor"), "joined", floor_rate=NATIVE_RATE[lang]["p75"] if CARRIED[lang] == "Fj" else None, **more)


def remedy5_arms(d, case, h, voice, rep):
    """The prompt pilot: does a slow voice's fault sit in the prompt's own pauses?
      A        current text, one call, the prompt as Part 2 serves it
      At       the same call under that prompt with its pauses cut short (the prompt-only change)
      Am       the first call again, given exactly the seconds At gets (the same time, no prompt change)
      Pj | Fj  the plan the language carries (Tamil Pj, Hindi Fj), prompt as served
      Pt | Ft  the same plan under the tightened prompt
      V9       joined text phrase by phrase, floor as Fj, ceiling at 0.9 of the voice's own rate (``VOICE_RATE``)"""
    lang = case["pair"][:2]
    plan_ = carried_plan(h, lang)
    v9 = segments(h, ("major", "minor"), "joined", floor_rate=NATIVE_RATE[lang]["p75"], ceil_rate=round(SLOW_SHARE * VOICE_RATE[voice], 3))
    return whole_if_single([
        reply(d, case, "A", "current", voice, rep, h),
        reply(d, case, "At", "current", voice, rep, h, prompt_edit=TIGHT),
        reply(d, case, "Am", "current", voice, rep, h, match_prompt=TIGHT),
        reply(d, case, CARRIED[lang], "joined", voice, rep, h, segments=plan_),
        reply(d, case, CARRIED[lang][0] + "t", "joined", voice, rep, h, segments=plan_, prompt_edit=TIGHT),
        reply(d, case, "V9", "joined", voice, rep, h, segments=v9)])


PROMPT_PILOT = {"ta": ("v3_gu_female_gu_ta", "fleurs_ta"), "hi": ("v3_gu_female_gu_hi", "fleurs_hi")}     # the slow prompt, then the control


def remedy_ta_v4():
    """Development replies of 5 to 25 s in the slow development prompt and the FLEURS control, six arms."""
    return remedy("remedy_ta_v4", "ta_v1", PROMPT_PILOT["ta"], kinds=("fact", "control", "medium"), arms=remedy5_arms)


def remedy_hi_v4():
    return remedy("remedy_hi_v4", "hi_v1", PROMPT_PILOT["hi"], kinds=("fact", "control", "medium"), arms=remedy5_arms)


PART2_VOICE = {"ta": "member_k_pvcmix_ta", "hi": "member_k_pvcmix_hi"}


def slow_held_out(d, lang, candidate, also=(), no_harm=()):
    """The held-out test of the fourth pilot's candidate: the second held-out replies of 5 to 25 s (``*_v3``) in the
    three held-out slow voices, three seeds: A, the candidate, and its matched control (for ``tight`` the same plan
    under the prompt as served; for V9 its seconds in one call, N9). ``also``: further arms in the slow voices,
    reported and not judged (``"V9"``). ``no_harm``: voices that get A, the candidate and its control only."""
    out = []
    for case in _cases(f"{lang}_v3", kinds={"fact", "control", "medium"}):
        h = C.handoff(case)
        for voice in HELD_OUT_SLOW[lang] + tuple(no_harm):
            v9 = lambda h=h, voice=voice: segments(h, ("major", "minor"), "joined", floor_rate=NATIVE_RATE[lang]["p75"], ceil_rate=round(SLOW_SHARE * VOICE_RATE[voice], 3))
            for rep in range(3):
                rows = [reply(d, case, "A", "current", voice, rep, h)]
                if candidate == TIGHT:
                    plan_ = carried_plan(h, lang)
                    rows += [reply(d, case, CARRIED[lang][0] + "t", "joined", voice, rep, h, segments=plan_, prompt_edit=TIGHT),
                             reply(d, case, CARRIED[lang], "joined", voice, rep, h, segments=plan_)]
                    if "V9" in also and voice not in no_harm:
                        rows.append(reply(d, case, "V9", "joined", voice, rep, h, segments=v9()))
                else:
                    rows += [reply(d, case, "V9", "joined", voice, rep, h, segments=v9()), reply(d, case, "N9", "joined", voice, rep, h, match_segments=v9())]
                out += whole_if_single(rows)
    return out


def confirm_ta_v3():
    """The held-out test of the tightened prompt: A, Pt, Pj and (reported) V9 in the three held-out slow voices; A, Pt
    and Pj in the Part 2 speaker's voice as a check that the edit does a fast prompt no harm."""
    return slow_held_out("confirm_ta_v3", "ta", TIGHT, also=("V9",), no_harm=(PART2_VOICE["ta"],))


def confirm_hi_v3():
    return slow_held_out("confirm_hi_v3", "hi", TIGHT, also=("V9",), no_harm=(PART2_VOICE["hi"],))


def same_seconds_held_out(d, lang):
    """A supplement to the held-out test, reported and not judged by a rule: the fourth pilot's same-seconds control
    (Am: the current handoff in one call under the prompt as served, given the seconds the tightened prompt would give
    it) on the second held-out replies in the three held-out slow voices, with A again on the same seeds."""
    out = []
    for case in _cases(f"{lang}_v3", kinds={"fact", "control", "medium"}):
        h = C.handoff(case)
        for voice in HELD_OUT_SLOW[lang]:
            for rep in range(3):
                out += [reply(d, case, "A", "current", voice, rep, h), reply(d, case, "Am", "current", voice, rep, h, match_prompt=TIGHT)]
    return out


def confirm_ta_v3m():
    return same_seconds_held_out("confirm_ta_v3m", "ta")


def confirm_hi_v3m():
    return same_seconds_held_out("confirm_hi_v3m", "hi")


def code_arms(d, case, h, voice, rep, tight):
    """The fifth stage's test: does a doubled code keep its repeat when it is not left in a phrase of its own?
      A        current text, one call
      Pj | Fj  the plan the language carries
      Kj       that plan with the keep rule: no cut that leaves a doubled code in a phrase of its own
    and, for a slow prompt (``tight``), under the prompt with its pauses cut short:
      Pt | Ft  the carried plan
      Kt       the carried plan with the keep rule
      St       the carried plan, where a phrase that holds a spelled code gets no fewer seconds than the prompt as
               served would give it (time for the code, phrases as they were)"""
    lang = case["pair"][:2]
    plan, base, keep = CARRIED[lang], carried_plan(h, lang), carried_plan(h, lang, keep_codes=True)
    rows = [reply(d, case, "A", "current", voice, rep, h), reply(d, case, plan, "joined", voice, rep, h, segments=base),
            reply(d, case, "Kj", "joined", voice, rep, h, segments=keep)]
    if tight:
        timed = served_codes(h, lang)
        rows += [reply(d, case, plan[0] + "t", "joined", voice, rep, h, segments=base, prompt_edit=TIGHT),
                 reply(d, case, "Kt", "joined", voice, rep, h, segments=keep, prompt_edit=TIGHT),
                 reply(d, case, "St", "joined", voice, rep, h, segments=timed, prompt_edit=TIGHT)]
    return whole_if_single(rows)


def code_test(d, lang):
    """The code replies (``*_v4``) in the three slow voices (six arms), the Part 2 speaker's and the FLEURS control
    (three arms), three seeds."""
    out = []
    for case in _cases(f"{lang}_v4"):
        h = C.handoff(case)
        for voice in HELD_OUT_SLOW[lang] + (PART2_VOICE[lang], f"fleurs_{lang}"):
            for rep in range(3):
                out += code_arms(d, case, h, voice, rep, tight=voice in HELD_OUT_SLOW[lang])
    return out


def codes_ta_v1():
    return code_test("codes_ta_v1", "ta")


def codes_hi_v1():
    return code_test("codes_hi_v1", "hi")


def smoke_v9():
    """The keep rule and the served floor on a reply that is not one of the test's: the vehicle-number reply of the
    second held-out set, every arm, in one slow voice and in the Part 2 speaker's."""
    out = []
    for lang, cid in (("ta", "tc09"), ("hi", "hc09")):
        for case in _cases(f"{lang}_v3", ids={cid}):
            h = C.handoff(case)
            out += code_arms("smoke_v9", case, h, HELD_OUT_SLOW[lang][0], 0, tight=True)
            out += code_arms("smoke_v9", case, h, PART2_VOICE[lang], 0, tight=False)
    return out


# What a word is, for dividing a grid's frames among the phrases (``grid_shares.py``): a syllable of a native-script
# word, a syllable of an English word, a syllable of a number word inside a fact, or a spelled symbol of a code.
UNIT_CLASSES = ("native", "english", "number", "spelled")
# Seconds the Part 2 speaker's one-call replies take per unit of each class (least squares over phrases, no constant
# term), fitted on the three exposed held-out reply sets (``*_v2``, ``*_v3``, ``*_v4``; arms A and S1 of every run up to
# prosody_smoke_11) and on no development reply. Frozen here so that a table built on them never changes.
CLASS_SECONDS = {"ta": {"native": 0.137, "english": 0.2094, "number": 0.1332, "spelled": 0.2149},          # 135 clips
                     "hi": {"native": 0.1412, "english": 0.1521, "number": 0.144, "spelled": 0.2159}}          # 148 clips


def unit_class(in_group: bool, typ: str | None, lang: str | None) -> str:
    """The class of one spoken word: ``in_group`` (part of a fact reading), its reader label and its language."""
    if in_group:
        return "spelled" if (typ or "").split(".")[0] == "ID" else "number"
    return "english" if lang == "en" else "native"


def phrase_units(h: Handoff, segs) -> list[dict]:
    """Per phrase of a plan: units of each class (syllables; a spelled symbol counts one)."""
    ws, out = h.words(), []
    for seg in segs:
        units = dict.fromkeys(UNIT_CLASSES, 0)
        for n in range(seg["words"][0], seg["words"][1] + 1):
            tok = h.tokens[ws[n]]
            kind = unit_class(tok.group is not None, tok.typ, tok.lang)
            units[kind] += 1 if kind == "spelled" else backend.syllables(tok.core)
        out.append(units)
    return out


def class_shares(h: Handoff, segs, lang: str) -> list[float]:
    """The share of a reply's frames each phrase gets when time goes by what the words are (``CLASS_SECONDS``)."""
    seconds = [sum(u[k] * CLASS_SECONDS[lang][k] for k in UNIT_CLASSES) for u in phrase_units(h, segs)]
    return [round(x / sum(seconds), 6) for x in seconds]


GRID = {"S1": {"mode": "plain", "hold": "full"}, "H1": {"mode": "hold", "hold": "full"}, "H2": {"mode": "hold", "hold": "short"},
            "L1": {"mode": "left", "hold": "full"},
            # after the first mechanics smoke: a hold of digital silence spreads
            "H3": {"mode": "hold", "hold": "full", "source": "own"}, "H4": {"mode": "hold", "hold": "short", "source": "own"},
            "H5": {"mode": "hold", "hold": "full", "bar": True}, "L0": {"mode": "left", "hold": "none"}, "L3": {"mode": "left", "hold": "short", "source": "own"},
            # after the pilot: the same grid as H3 with its frames divided among the phrases by what the words are
            "H6": {"mode": "hold", "hold": "full", "source": "own", "split": "class"},
            # seventh stage: H4 under guidance 3.0 (``GRID_GEN``); H4 with the push towards the text at 4.0 and towards the prompt at 1.0
            "H4G30": {"mode": "hold", "hold": "short", "source": "own"}, "H4X41": {"mode": "hold", "hold": "short", "source": "own", "split": [4.0, 1.0]},
            # eighth stage: the plan's structure in the grid and layer-disentangled guidance, in one call
            "H4Lc41": {"mode": "hold", "hold": "short", "source": "own", "split": {"text": [4.0, 4.0] + [2.0] * 6, "prompt": [1.0, 1.0] + [2.0] * 6}},
            # after step 2's speaker criteria: the holds with the one split that keeps the voice
            "H4X42": {"mode": "hold", "hold": "short", "source": "own", "split": [4.0, 2.0]},
            # one call per sentence with the plan's short holds inside it (first audio after the first sentence)
            "S4X42": {"mode": "sentences", "hold": "short", "source": "own", "split": [4.0, 2.0]},
            "S4Lc41": {"mode": "sentences", "hold": "short", "source": "own", "split": {"text": [4.0, 4.0] + [2.0] * 6, "prompt": [1.0, 1.0] + [2.0] * 6}}}
# ninth stage: the holds with the voice-anchored order of the pushes (``infill.guided_voice``)
GRID.update(H4V42={"mode": "hold", "hold": "short", "source": "own", "split": {"anchor": "voice", "text": 4.0, "prompt": 2.0}},
            H4V62={"mode": "hold", "hold": "short", "source": "own", "split": {"anchor": "voice", "text": 6.0, "prompt": 2.0}})
# ninth stage, after the sentence line was read: its first call no longer than 5 s of planned speech (``infill.first_capped``)
GRID.update(S4X42c=dict(GRID["S4X42"], first_cap_s=5.0))
# ... and, after its smoke, the same with that first call under the package's own guidance (two rows a step)
GRID.update(S4X42p=dict(GRID["S4X42c"], first_plain=True))
# the ninth stage's fourth line: S4X42p with the voice-anchored order for every call after the first
GRID.update(S4V42p=dict(GRID["S4X42p"], split={"anchor": "voice", "text": 4.0, "prompt": 2.0}))
# the ninth stage's fifth line (Tamil): the sentence architecture with each sentence's speech at its own one-call length
GRID.update(S4X42pm=dict(GRID["S4X42p"], room="mid"))           # the ninth line: between the two rooms
# the eleventh line: every call after the first starts with the last phrase of the call before it (``infill.by_sentence``)
GRID.update(S4X42pk=dict(GRID["S4X42p"], carry=1), S4X42prk=dict(GRID["S4X42p"], room="call", carry=1), S4X42pmk=dict(GRID["S4X42p"], room="mid", carry=1))
GRID.update(S4X42pr=dict(GRID["S4X42p"], room="call"),
            S4Lc41pr=dict(GRID["S4X42p"], split={"text": [4.0, 4.0] + [2.0] * 6, "prompt": [1.0, 1.0] + [2.0] * 6}, room="call"))
# ninth stage, third line: the holds with X42's pushes and a push towards the voice alone
GRID.update(H4Y4205=dict(GRID["H4X42"], split={"text": 4.0, "prompt": 2.0, "voice": 0.5}),
            H4Y421=dict(GRID["H4X42"], split={"text": 4.0, "prompt": 2.0, "voice": 1.0}),
            H4Y422=dict(GRID["H4X42"], split={"text": 4.0, "prompt": 2.0, "voice": 2.0}))
# ninth stage, second line: the speech of the grid gets the one call's own frames, divided by text weight (``infill.call_room``)
GRID.update(H4Lc41r=dict(GRID["H4Lc41"], room="call"), H4X42r=dict(GRID["H4X42"], room="call"))
GRID_GEN = {"H4G30": {"guidance_scale": 3.0}}                    # generator settings of a grid arm, when not the defaults


def grid_arms(d, case, h, voice, rep, arms=("S1", "H1", "L1"), prompt_edit=None):
    """The sixth stage: the plan a language carries, written into the generator's own grid (``infill``).
      A        current text, one call
      Pj | Fj  the carried plan, one call per phrase (each phrase cut to its speech and joined with digital silence)
      S1       the joined text in one call, in a grid as long as H1's with nothing filled (the same frames, no structure)
      H1       one call: each phrase's own frames, and between two phrases the plan's silence already in the grid
      H2       as H1 with short holds (0.2 s less each): the phrases' own quiet edges make up the rest
      L1       one call per phrase in H1's grid: everything generated so far is in the grid when a phrase is generated
      H3 | H4  as H1 | H2 with holds made of a pause the model itself wrote under the same prompt (its calibration clips)
      H5       as H1, and the codec's first-layer code for digital silence may be written nowhere outside the holds
      L0       as L1 with no hold: each phrase's frames follow the last phrase's directly
      L3       as L1 with short holds made of the model's own pause
      H6       as H3, the reply's frames divided among its phrases by class seconds (``class_shares``), not by the length rule
    A reply of one phrase has nothing to hold: every arm but A is then the same single call."""
    lang = case["pair"][:2]
    plan_ = carried_plan(h, lang)
    rows = [reply(d, case, "A", "current", voice, rep, h), reply(d, case, CARRIED[lang], "joined", voice, rep, h, segments=plan_, prompt_edit=prompt_edit)]
    for arm in arms:
        g = dict({"source": "zero"}, **GRID[arm])
        if g.get("split") == "class":                               # the frames divided by what the words are, not by the length rule
            g["shares"] = class_shares(h, plan_, lang)
        elif g.get("split") == "weight":                            # ... or by the rule's own text weight, with no allowance for a short text
            total = sum(backend.text_weight(seg["text"]) for seg in plan_)
            g["shares"] = [round(backend.text_weight(seg["text"]) / total, 6) for seg in plan_]
        rows.append(reply(d, case, arm, "joined", voice, rep, h, segments=plan_, prompt_edit=prompt_edit, grid=g, gen=GRID_GEN.get(arm)))
    return whole_if_single(rows)


def smoke_v10():
    """The grid path (sixth stage, mechanics). A development reply of several phrases in the Part 2 speaker's voice
    and in the slow development prompt; a development message of 15-25 s and the vehicle-number reply of the second
    held-out set (read in two tests already) in the Part 2 speaker's voice. One seed, every grid arm."""
    d, out, arms = "smoke_v10", [], ("S1", "H1", "H2", "L1")
    for lang in ("ta", "hi"):
        for case in _cases(f"{lang}_v1", ids={f"{lang}05", f"{lang}_mid1"}):
            h = C.handoff(case)
            out += grid_arms(d, case, h, PART2_VOICE[lang], 0, arms)
            if case["kind"] != "medium":
                out += grid_arms(d, case, h, PROMPT_PILOT[lang][0], 0, arms)
        for case in _cases(f"{lang}_v3", ids={f"{lang[0]}c09"}):
            out += grid_arms(d, case, C.handoff(case), PART2_VOICE[lang], 0, arms)
    return out


def smoke_v11():
    """The grid path a second time, after the first smoke showed that a hold of digital silence spreads: the same
    replies, voices and seed as ``smoke_v10`` with the arms that might not (H3, H4, H5, L0, L3), and each voice's
    calibration clips, from which a hold of its own pause is made."""
    d, out, arms = "smoke_v11", [], ("S1", "H3", "H4", "H5", "L0", "L3")
    for lang in ("ta", "hi"):
        for voice in (PART2_VOICE[lang], PROMPT_PILOT[lang][0]):
            out += calibration(d, lang, voice)
        for case in _cases(f"{lang}_v1", ids={f"{lang}05", f"{lang}_mid1"}):
            h = C.handoff(case)
            out += grid_arms(d, case, h, PART2_VOICE[lang], 0, arms)
            if case["kind"] != "medium":
                out += grid_arms(d, case, h, PROMPT_PILOT[lang][0], 0, arms)
        for case in _cases(f"{lang}_v3", ids={f"{lang[0]}c09"}):
            out += grid_arms(d, case, C.handoff(case), PART2_VOICE[lang], 0, arms)
    return out


def grid_pilot(d, lang, arms=("S1", "H3", "H4", "L0", "L3")):
    """The sixth stage's pilot: the development replies of 5 to 25 s in the Part 2 speaker's voice and the FLEURS
    control, three seeds: A, the carried plan, the same grid with nothing filled, and the four arms that passed the
    mechanics smokes; each voice's calibration clips first, from which a hold of its own pause is made."""
    voices_ = (PART2_VOICE[lang], f"fleurs_{lang}")
    out = []
    for voice in voices_:
        out += calibration(d, lang, voice)
    return out + remedy(d, f"{lang}_v1", voices_, kinds=("fact", "control", "medium"),
                        arms=lambda d_, case, h, voice, rep: grid_arms(d_, case, h, voice, rep, arms))


def slow_grid(d, lang):
    """Step 4 of the sixth stage: the development single replies in the slow development prompt, three seeds.
      A        current text, one call, the prompt as served
      At       the same call under the prompt with its pauses cut short
      Pt | Ft  the carried plan under that prompt (the best measured for slow prompts so far)
      H3       the plan's silences held in one call, prompt as served
      Ht       the same under the tightened prompt; its holds are made of a pause the model wrote under that prompt
    Calibration clips under both prompts first."""
    voice = PROMPT_PILOT[lang][0]
    out = calibration(d, lang, voice) + calibration(d, lang, voice, TIGHT)
    for case in _cases(f"{lang}_v1", kinds={"fact", "control"}):
        h = C.handoff(case)
        for rep in range(3):
            out += slow_grid_arms(d, case, h, voice, rep)
    return out


def slow_grid_arms(d, case, h, voice, rep, served_holds=True):
    """A, At, the carried plan under the tightened prompt, Ht, and (``served_holds``) H3."""
    lang = case["pair"][:2]
    plan, plan_ = CARRIED[lang], carried_plan(h, lang)
    held = dict({"source": "zero"}, **GRID["H3"])
    rows = [reply(d, case, "A", "current", voice, rep, h), reply(d, case, "At", "current", voice, rep, h, prompt_edit=TIGHT),
            reply(d, case, plan[0] + "t", "joined", voice, rep, h, segments=plan_, prompt_edit=TIGHT)]
    if served_holds:
        rows.append(reply(d, case, "H3", "joined", voice, rep, h, segments=plan_, grid=dict(held)))
    rows.append(reply(d, case, "Ht", "joined", voice, rep, h, segments=plan_, grid=dict(held), prompt_edit=TIGHT))
    return whole_if_single(rows)


def slow_grid_held_out(d, lang):
    """The held-out test of Ht: the third fresh single replies (``*_v5``) in the three held-out slow voices, three
    seeds: A, Ht, and beside them At and the carried plan under the tightened prompt. Calibration clips (development
    replies) under both prompts of each voice first."""
    out = []
    for voice in HELD_OUT_SLOW[lang]:
        out += calibration(d, lang, voice) + calibration(d, lang, voice, TIGHT)
    for case in _cases(f"{lang}_v5", kinds={"fact", "control"}):
        h = C.handoff(case)
        for voice in HELD_OUT_SLOW[lang]:
            for rep in range(3):
                out += slow_grid_arms(d, case, h, voice, rep, served_holds=False)
    return out


def gridslow_confirm_ta_v1():
    return slow_grid_held_out("gridslow_confirm_ta_v1", "ta")


def gridslow_confirm_hi_v1():
    return slow_grid_held_out("gridslow_confirm_hi_v1", "hi")


def grid_held_out(d, lang, arms=("H3",), cases="v5"):
    """Held silences in one call against the current handoff, on the third fresh replies (``*_v5``, all lengths) in
    the Part 2 speaker's voice and the FLEURS control, three seeds: A, the carried plan and H3 (``arms``: the grid
    arms; ``cases``: another set of fresh replies)."""
    voices_ = (PART2_VOICE[lang], f"fleurs_{lang}")
    out = []
    for voice in voices_:
        out += calibration(d, lang, voice)
    return out + remedy(d, f"{lang}_{cases}", voices_, kinds=("fact", "control", "medium"),
                        arms=lambda d_, case, h, voice, rep: grid_arms(d_, case, h, voice, rep, arms))


def grid_confirm_ta_v1():
    return grid_held_out("grid_confirm_ta_v1", "ta")


def grid_confirm_hi_v1():
    return grid_held_out("grid_confirm_hi_v1", "hi")


SECOND_LOOK = ("S1", "H3", "H4")


def grid_confirm_ta_v2():
    """A second look at the fresh replies after test B was read (not a held-out test): the same replies, voices,
    seeds and calibration clips, with the grid with nothing held (S1) and the short holds (H4) beside H3."""
    return grid_held_out("grid_confirm_ta_v2", "ta", SECOND_LOOK)


def grid_confirm_hi_v2():
    return grid_held_out("grid_confirm_hi_v2", "hi", SECOND_LOOK)


# The seventh stage: the generator's own settings in one call (README). Each arm changes one thing against the
# defaults (32 steps, guidance 2.0, t_shift 0.1, position temperature 5.0); the last changes two.
SAMPLER = {"G10": {"guidance_scale": 1.0}, "G30": {"guidance_scale": 3.0}, "G40": {"guidance_scale": 4.0},
               "N16": {"num_step": 16}, "N64": {"num_step": 64}, "O10": {"position_temperature": 1.0}, "T03": {"t_shift": 0.3},
               "G30N64": {"guidance_scale": 3.0, "num_step": 64}}
SAMPLER_SLOW = ("G10", "G30", "N64")


def sampler_arms(d, case, h, voice, rep, arms=tuple(SAMPLER), plan=True):
    """The current handoff in one call under the generator's defaults (A) and under each setting of ``arms``: the
    same text, prompt, length rule and seed. ``plan``: the plan the language carries beside them, as the reference."""
    rows = [reply(d, case, "A", "current", voice, rep, h)]
    if plan:
        lang = case["pair"][:2]
        rows.append(reply(d, case, CARRIED[lang], "joined", voice, rep, h, segments=carried_plan(h, lang)))
    rows += [reply(d, case, arm, "current", voice, rep, h, gen=SAMPLER[arm]) for arm in arms]
    return whole_if_single(rows)


def sampler_pilot(d, lang):
    """The seventh stage's pilot: development replies, three seeds. The Part 2 speaker's voice: single replies and the
    messages of 15-25 s, A, the carried plan and every setting. The slow development prompt: single replies, A and
    three settings (guidance down, guidance up, twice the steps)."""
    fast, slow = PART2_VOICE[lang], PROMPT_PILOT[lang][0]
    out = remedy(d, f"{lang}_v1", (fast,), kinds=("fact", "control", "medium"), arms=sampler_arms)
    return out + remedy(d, f"{lang}_v1", (slow,), kinds=("fact", "control"),
                        arms=lambda d_, case, h, voice, rep: sampler_arms(d_, case, h, voice, rep, SAMPLER_SLOW, plan=False))


# Step 2 of the seventh stage (README): the push towards the text and the push towards the prompt set apart
# (``infill.fill(split=(text, prompt))``; the package's 2.0 is both at 2.0), and held silences under guidance 3.0.
SPLIT = {"X42": (4.0, 2.0), "X41": (4.0, 1.0), "X24": (2.0, 4.0), "X21": (2.0, 1.0), "X20": (2.0, 0.0),
             "X22": (2.0, 2.0),                                       # both pushes at the package's: the mechanics arm of ``smoke_v12``
             "X62": (6.0, 2.0), "X63": (6.0, 3.0), "X84": (8.0, 4.0)}       # eighth stage: the push towards the prompt kept at 2.0 or more
SPLIT_FAST, SPLIT_SLOW = ("X42", "X41", "X24"), ("X21", "X20", "X41")


def layered(coarse, fine, k=2, layers=8):
    """A layered split (``infill.layered``): the first ``k`` codebook layers get the pushes ``coarse`` = (text,
    prompt), the others ``fine``."""
    return {"text": [float(coarse[0])] * k + [float(fine[0])] * (layers - k), "prompt": [float(coarse[1])] * k + [float(fine[1])] * (layers - k)}


# The eighth stage (README): layer-disentangled guidance. The first codebook layers hold content and timing (a frame's
# silence is read from layer 0 alone in 0.92 of frames, from the later layers in 0.70 to 0.81); the push towards the
# text goes there, the push towards the prompt stays on the layers that carry the voice.
LAYERED = {"Lc41": layered((4.0, 1.0), (2.0, 2.0), 2), "L1c41": layered((4.0, 1.0), (2.0, 2.0), 1), "Lc41f3": layered((4.0, 1.0), (2.0, 3.0), 2),
               "Lc20": layered((2.0, 0.0), (2.0, 2.0), 2), "Lc40": layered((4.0, 0.0), (2.0, 2.0), 2)}


# The ninth stage (README): the same two pushes in the other order. The third row sees the prompt and not the reply's
# text, so the push towards the text is what the text adds in this voice (``infill.guided_voice``).
ANCHORED = {"V22": (2.0, 2.0), "V42": (4.0, 2.0), "V62": (6.0, 2.0), "V82": (8.0, 2.0)}


# The ninth stage's third line (README): the eighth stage's split (the words come back through the voiceless row) and
# an independent push towards the speaker with no text in it (``infill.guided_both``), four rows a step.
BOOSTED = {"Y420": (4.0, 2.0, 0.0), "Y421": (4.0, 2.0, 1.0), "Y422": (4.0, 2.0, 2.0),
               "Y4205": (4.0, 2.0, 0.5)}                              # added after smoke_v17, before any pilot audio


def split_of(arm):
    """The pushes of a one-call split arm: ``[text, prompt]``, a layered dict, an anchored dict, or a boosted dict."""
    if arm in BOOSTED:
        x, p, v = BOOSTED[arm]
        return {"text": x, "prompt": p, "voice": v}
    if arm in ANCHORED:
        return {"anchor": "voice", "text": ANCHORED[arm][0], "prompt": ANCHORED[arm][1]}
    return dict(LAYERED[arm]) if arm in LAYERED else list(SPLIT[arm])


def split_reply(d, case, h, voice, rep, arm):
    """The current handoff in one call at the generator's own length, through the study's loop, with the two pushes of
    ``SPLIT[arm]`` or ``LAYERED[arm]``: A's text, voice, seed and frames."""
    return reply(d, case, arm, "current", voice, rep, h, grid={"mode": "whole", "split": split_of(arm)})


def sampler_step2(d, lang):
    """Development replies, three seeds. The Part 2 speaker's voice (single replies and the messages of 15-25 s): A,
    the carried plan, H4 (the grid pilot's clips), H4 under guidance 3.0, and three settings of the two pushes; its
    calibration clips first, for the holds. The slow development prompt (single replies): A and three settings."""
    fast, slow = PART2_VOICE[lang], PROMPT_PILOT[lang][0]
    out = calibration(d, lang, fast)
    out += remedy(d, f"{lang}_v1", (fast,), kinds=("fact", "control", "medium"),
                  arms=lambda d_, case, h, voice, rep: grid_arms(d_, case, h, voice, rep, ("H4", "H4G30"))
                  + [split_reply(d_, case, h, voice, rep, arm) for arm in SPLIT_FAST])
    return out + remedy(d, f"{lang}_v1", (slow,), kinds=("fact", "control"),
                        arms=lambda d_, case, h, voice, rep: [reply(d_, case, "A", "current", voice, rep, h)]
                        + [split_reply(d_, case, h, voice, rep, arm) for arm in SPLIT_SLOW])


def sampler2_ta_v1():
    return sampler_step2("sampler2_ta_v1", "ta")


def sampler2b_ta_v1():
    """The control of step 2's split arms, after ``smoke_v12`` showed that a batch of three is not neutral: the same
    development replies, voices and seeds, A and both pushes at 2.0 through the three-row path (X22). What X22 moves
    against A is what the extra row alone does."""
    d, fast, slow = "sampler2b_ta_v1", PART2_VOICE["ta"], PROMPT_PILOT["ta"][0]
    arms = lambda d_, case, h, voice, rep: [reply(d_, case, "A", "current", voice, rep, h), split_reply(d_, case, h, voice, rep, "X22")]
    return remedy(d, "ta_v1", (fast,), kinds=("fact", "control", "medium"), arms=arms) + remedy(d, "ta_v1", (slow,), kinds=("fact", "control"), arms=arms)


FAST_ONE_CALL, FAST_GRID, SLOW_ONE_CALL = ("X22", "X41", "Lc41", "L1c41", "Lc41f3"), ("H4", "H4X41", "H4Lc41"), ("X22", "X20", "Lc20", "Lc40")


def layer_fast(d, lang, cases_=None):
    """The eighth stage in the Part 2 speaker's voice (development replies unless ``cases_``, three seeds): A, the
    carried plan, the one-call split arms (``FAST_ONE_CALL``) and the plan's structure in one call (``FAST_GRID``),
    after the voice's calibration clips."""
    voice = PART2_VOICE[lang]
    return calibration(d, lang, voice) + remedy(d, cases_ or f"{lang}_v1", (voice,), kinds=("fact", "control", "medium"),
                                                arms=lambda d_, case, h, v, rep: grid_arms(d_, case, h, v, rep, FAST_GRID)
                                                + [split_reply(d_, case, h, v, rep, arm) for arm in FAST_ONE_CALL])


def layer_slow(d, lang):
    """The eighth stage in the slow development prompt: single development replies, three seeds, A and ``SLOW_ONE_CALL``."""
    return remedy(d, f"{lang}_v1", (PROMPT_PILOT[lang][0],), kinds=("fact", "control"),
                  arms=lambda d_, case, h, v, rep: [reply(d_, case, "A", "current", v, rep, h)] + [split_reply(d_, case, h, v, rep, arm) for arm in SLOW_ONE_CALL])


def layer_fast_ta_v1():
    return layer_fast("layer_fast_ta_v1", "ta")


def layer_fast_hi_v1():
    return layer_fast("layer_fast_hi_v1", "hi")


def layer_slow_ta_v1():
    return layer_slow("layer_slow_ta_v1", "ta")


def layer_slow_hi_v1():
    return layer_slow("layer_slow_hi_v1", "hi")


def layer_extra_v1():
    """Declared after step 2's speaker criteria, before any audio of the eighth stage: the plan's short holds with
    X42's pushes (H4X42) in both languages, beside A, the carried plan and H4, in the Part 2 speaker's voice
    (development replies, three seeds, calibration clips first); and in Hindi X42 itself, which has not been run."""
    d, out = "layer_extra_v1", []
    for lang in ("ta", "hi"):
        voice = PART2_VOICE[lang]
        extra = ("X42",) if lang == "hi" else ()
        out += calibration(d, lang, voice)
        out += remedy(d, f"{lang}_v1", (voice,), kinds=("fact", "control", "medium"),
                      arms=lambda d_, case, h, v, rep, extra=extra: grid_arms(d_, case, h, v, rep, ("H4", "H4X42"))
                      + [split_reply(d_, case, h, v, rep, a) for a in extra])
    return out


PUSH_FAST, PUSH_SLOW = ("X42", "X62", "X63", "X84"), ("X42", "X62", "X63")


def push_family(d, lang):
    """The eighth stage's second family (README): the push towards the prompt kept at 2.0 or more, the push towards the
    text raised. Development replies, three seeds: the Part 2 speaker (A, the plan, ``PUSH_FAST``) and the slow
    development prompt (single replies: A, ``PUSH_SLOW``)."""
    fast, slow = PART2_VOICE[lang], PROMPT_PILOT[lang][0]
    lang_plan = CARRIED[lang]
    out = remedy(d, f"{lang}_v1", (fast,), kinds=("fact", "control", "medium"),
                 arms=lambda d_, case, h, v, rep: [reply(d_, case, "A", "current", v, rep, h),
                                                   reply(d_, case, lang_plan, "joined", v, rep, h, segments=carried_plan(h, lang))]
                 + [split_reply(d_, case, h, v, rep, a) for a in PUSH_FAST])
    out += remedy(d, f"{lang}_v1", (slow,), kinds=("fact", "control"),
                  arms=lambda d_, case, h, v, rep: [reply(d_, case, "A", "current", v, rep, h)] + [split_reply(d_, case, h, v, rep, a) for a in PUSH_SLOW])
    return whole_if_single(out)


def push_ta_v1():
    return push_family("push_ta_v1", "ta")


def push_hi_v1():
    return push_family("push_hi_v1", "hi")


SLOWFIX = ("At", "Ht", "AtX42", "HtX42")


# the ninth stage's tenth line: the slow arrangement (HtW331's holds and pushes under the tightened prompt) one call per
# sentence, the first call no longer than 5 s of planned speech and, when a call follows it, under the package's own two
# rows (``infill.plain_first``), so that a reply of one call keeps its pushes
SLOWSENT = {"mode": "sentences", "first_cap_s": 5.0, "first_plain": "several", "split": {"text": 3.0, "prompt": 3.0, "voice": 1.0, "voice_from": "served"}}


def served_codes(h, lang):
    """The carried plan with ``served_floor`` on every phrase that holds a spelled code (the fifth stage's St): under an
    edited prompt that phrase gets no fewer seconds than the prompt as served would give it (``job.phrase_seconds``)."""
    rows = [dict(row, served_floor=True) if row.get("spelled") else row for row in carried_plan(h, lang, mark_spelled=True)]
    return [{k: v for k, v in row.items() if k != "spelled"} for row in rows]


def slowfix_arms(d, case, h, voice, rep, arms=SLOWFIX):
    """A, the plan under the tightened prompt, and ``arms`` among: At (the tightened prompt in one call), Ht (with the
    plan's held silences), AtX42 and HtX42 (the same with the push towards the text at 4.0, towards the prompt 2.0)."""
    lang = case["pair"][:2]
    plan, plan_ = CARRIED[lang], carried_plan(h, lang)
    coded = served_codes(h, lang)
    held = dict({"source": "zero"}, **GRID["H3"])
    made = {"At": lambda: reply(d, case, "At", "current", voice, rep, h, prompt_edit=TIGHT),
                "Ht": lambda: reply(d, case, "Ht", "joined", voice, rep, h, segments=plan_, grid=dict(held), prompt_edit=TIGHT),
                "AtX42": lambda: reply(d, case, "AtX42", "current", voice, rep, h, prompt_edit=TIGHT, grid={"mode": "whole", "split": [4.0, 2.0]}),
                "HtX42": lambda: reply(d, case, "HtX42", "joined", voice, rep, h, segments=plan_, grid=dict(held, split=[4.0, 2.0]), prompt_edit=TIGHT),
                # the ninth stage: the same with the voice-anchored order of the pushes
                "AtV42": lambda: reply(d, case, "AtV42", "current", voice, rep, h, prompt_edit=TIGHT, grid={"mode": "whole", "split": split_of("V42")}),
                "HtV42": lambda: reply(d, case, "HtV42", "joined", voice, rep, h, segments=plan_, grid=dict(held, split=split_of("V42")), prompt_edit=TIGHT),
                # the ninth stage's third line: HtX42 with a push towards the voice alone
                "HtY4205": lambda: reply(d, case, "HtY4205", "joined", voice, rep, h, segments=plan_, grid=dict(held, split=split_of("Y4205")), prompt_edit=TIGHT),
                "HtY421": lambda: reply(d, case, "HtY421", "joined", voice, rep, h, segments=plan_, grid=dict(held, split=split_of("Y421")), prompt_edit=TIGHT),
                "HtY422": lambda: reply(d, case, "HtY422", "joined", voice, rep, h, segments=plan_, grid=dict(held, split=split_of("Y422")), prompt_edit=TIGHT),
                # the sixth line: the prompt's pauses cut to 0.25 s, with the plan's held silences
                "Hs": lambda: reply(d, case, "Hs", "joined", voice, rep, h, segments=plan_, grid=dict(held), prompt_edit=SOFT),
                # the seventh line: the tightened prompt sets the pace, the push towards the voice alone uses the prompt as served
                "HtW421": lambda: reply(d, case, "HtW421", "joined", voice, rep, h, segments=plan_, prompt_edit=TIGHT,
                                     grid=dict(held, split={"text": 4.0, "prompt": 2.0, "voice": 1.0, "voice_from": "served"})),
                "HtW422": lambda: reply(d, case, "HtW422", "joined", voice, rep, h, segments=plan_, prompt_edit=TIGHT,
                                     grid=dict(held, split={"text": 4.0, "prompt": 2.0, "voice": 2.0, "voice_from": "served"})),
                # the eighth line: the push towards the (tightened) prompt raised to 3.0, its long pauses being cut already
                "HtW431": lambda: reply(d, case, "HtW431", "joined", voice, rep, h, segments=plan_, prompt_edit=TIGHT,
                                     grid=dict(held, split={"text": 4.0, "prompt": 3.0, "voice": 1.0, "voice_from": "served"})),
                "HtW331": lambda: reply(d, case, "HtW331", "joined", voice, rep, h, segments=plan_, prompt_edit=TIGHT,
                                     grid=dict(held, split={"text": 3.0, "prompt": 3.0, "voice": 1.0, "voice_from": "served"})),
                "HsX42": lambda: reply(d, case, "HsX42", "joined", voice, rep, h, segments=plan_, grid=dict(held, split=[4.0, 2.0]), prompt_edit=SOFT),
                "HsY421": lambda: reply(d, case, "HsY421", "joined", voice, rep, h, segments=plan_, grid=dict(held, split=split_of("Y421")), prompt_edit=SOFT),
                # the tenth line: HtW331 one call per sentence (``SLOWSENT``), with each phrase's own room or the middle room
                "StW331p": lambda: reply(d, case, "StW331p", "joined", voice, rep, h, segments=plan_, prompt_edit=TIGHT, grid=dict(held, **SLOWSENT)),
                "StW331pm": lambda: reply(d, case, "StW331pm", "joined", voice, rep, h, segments=plan_, prompt_edit=TIGHT, grid=dict(held, room="mid", **SLOWSENT)),
                # the eleventh line: the same with the last phrase of a call carried into the next
                "StW331pk": lambda: reply(d, case, "StW331pk", "joined", voice, rep, h, segments=plan_, prompt_edit=TIGHT, grid=dict(held, carry=1, **SLOWSENT)),
                "StW331pmk": lambda: reply(d, case, "StW331pmk", "joined", voice, rep, h, segments=plan_, prompt_edit=TIGHT, grid=dict(held, room="mid", carry=1, **SLOWSENT)),
                # the twelfth line: the same, a phrase that holds a spelled code at no fewer seconds than the prompt as served gives it
                "HtW331c": lambda: reply(d, case, "HtW331c", "joined", voice, rep, h, segments=coded, prompt_edit=TIGHT,
                                      grid=dict(held, split={"text": 3.0, "prompt": 3.0, "voice": 1.0, "voice_from": "served"})),
                "StW331pkc": lambda: reply(d, case, "StW331pkc", "joined", voice, rep, h, segments=coded, prompt_edit=TIGHT, grid=dict(held, carry=1, **SLOWSENT))}
    rows = [reply(d, case, "A", "current", voice, rep, h), reply(d, case, plan[0] + "t", "joined", voice, rep, h, segments=plan_, prompt_edit=TIGHT)]
    return whole_if_single(rows + [made[a]() for a in arms])


def slowfix(d, lang):
    """The eighth stage's third line: a slow prompt with its own pauses cut short, and the push towards the text.
    The development single replies in the slow development prompt, three seeds, calibration clips under both prompts."""
    voice = PROMPT_PILOT[lang][0]
    out = calibration(d, lang, voice) + calibration(d, lang, voice, TIGHT)
    return out + remedy(d, f"{lang}_v1", (voice,), kinds=("fact", "control"), arms=slowfix_arms)


def slowfix_ta_v1():
    return slowfix("slowfix_ta_v1", "ta")


def slowfix_hi_v1():
    return slowfix("slowfix_hi_v1", "hi")


def sentence_pilot(d, lang):
    """The sentence-by-sentence variant of the architecture (README): development replies, three seeds, the Part 2
    speaker's voice after its calibration clips: A, the plan, H4X42 and H4Lc41 (one call; the pilot's clips again),
    S4X42 and S4Lc41 (one call per sentence, the same holds and pushes inside each)."""
    voice = PART2_VOICE[lang]
    arms = lambda d_, case, h, v, rep: grid_arms(d_, case, h, v, rep, ("H4X42", "H4Lc41", "S4X42", "S4Lc41"))
    out = calibration(d, lang, voice) + remedy(d, f"{lang}_v1", (voice,), kinds=("fact", "control", "medium"), arms=arms)
    for name in ("v2", "v3", "v5"):                                   # the earlier fresh sets' 15-25 s messages, read once already
        out += remedy(d, f"{lang}_{name}", (voice,), kinds=("medium",), arms=arms)
    return out


def sentence_ta_v1():
    return sentence_pilot("sentence_ta_v1", "ta")


def sentence_hi_v1():
    return sentence_pilot("sentence_hi_v1", "hi")


def layer_held_out(d, lang, one_call=None, architecture=None, slow=None, cases_=None):
    """The eighth stage's held-out round on the fifth fresh replies (``*_v7``), three seeds, for the arms the pilot
    carried in a language (README): in the Part 2 speaker's voice and the FLEURS control, A, the carried plan, the
    one-call arm and the architecture arm; in the three held-out slow voices (single replies), A and the slow arm.
    Calibration clips (development replies) first wherever a grid arm needs the voice's own pause. ``cases_``: another
    set of fresh replies (the ninth stage's round: ``*_v8``)."""
    out, fresh = [], cases_ or f"{lang}_v7"
    as_tuple = lambda x: tuple(a for a in ((x,) if isinstance(x, str) else (x or ())) if a)
    grid, calls = as_tuple(architecture), as_tuple(one_call)
    if grid or calls:
        voices_ = (PART2_VOICE[lang], f"fleurs_{lang}")
        for voice in voices_ if grid else ():
            out += calibration(d, lang, voice)
        out += remedy(d, fresh, voices_, kinds=("fact", "control", "medium"),
                      arms=lambda d_, case, h, v, rep: grid_arms(d_, case, h, v, rep, grid) + [split_reply(d_, case, h, v, rep, a) for a in calls])
    if slow in SLOWFIX or str(slow or "").startswith(("AtV", "HtV", "HtY", "Hs", "HtW")):   # the tightened prompt (or the soft cut), calibration under each
        edits = (TIGHT, SOFT) if str(slow).startswith("Hs") else (TIGHT,)
        for voice in HELD_OUT_SLOW[lang]:
            out += calibration(d, lang, voice) + [r for e in edits for r in calibration(d, lang, voice, e)]
        out += remedy(d, fresh, HELD_OUT_SLOW[lang], kinds=("fact", "control"),
                      arms=lambda d_, case, h, v, rep: slowfix_arms(d_, case, h, v, rep, (slow,)))
    elif slow:
        out += remedy(d, fresh, HELD_OUT_SLOW[lang], kinds=("fact", "control"),
                      arms=lambda d_, case, h, v, rep: [reply(d_, case, "A", "current", v, rep, h), split_reply(d_, case, h, v, rep, slow)])
    return whole_if_single(out)


def layer_choice() -> dict:
    """What the eighth stage's pilot carried, per language (``layer_choice.json``, written once the rules have chosen
    and before any audio of the held-out round): {lang: {one_call: [...], architecture: [...], slow: arm | null}}."""
    path = HERE / "layer_choice.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def layer_confirm(lang):
    """The held-out round in the Part 2 speaker's voice and the FLEURS control (the one-call and architecture arms)."""
    c = layer_choice().get(lang) or {}
    return layer_held_out(f"layer_confirm_{lang}_v1", lang, c.get("one_call"), c.get("architecture"))


def layer_confirm_slow(lang):
    """The held-out round in the three held-out slow voices (the slow arm), frozen on its own once it is chosen."""
    c = layer_choice().get(lang) or {}
    return layer_held_out(f"layer_confirm_slow_{lang}_v1", lang, slow=c.get("slow"))


def layer_confirm_ta_v1():
    return layer_confirm("ta")


def layer_confirm_hi_v1():
    return layer_confirm("hi")


def layer_confirm_slow_ta_v1():
    return layer_confirm_slow("ta")


def layer_confirm_slow_hi_v1():
    return layer_confirm_slow("hi")


def smoke_v13():
    """Mechanics of layered guidance: one development reply and one 15-25 s message a language in the Part 2 speaker's
    voice, one seed: A, X22, Lc41 and H4Lc41 (its calibration clips first). The bind stage records whether the
    layered form with every layer at the package's pushes gives the scalar split's tokens (``split_parity``)."""
    d, out = "smoke_v13", []
    for lang in ("ta", "hi"):
        voice = PART2_VOICE[lang]
        out += calibration(d, lang, voice)
        for case in _cases(f"{lang}_v1", ids={f"{lang}05", f"{lang}_mid1"}):
            h = C.handoff(case)
            out += grid_arms(d, case, h, voice, 0, ("H4Lc41",)) + [split_reply(d, case, h, voice, 0, arm) for arm in ("X22", "Lc41")]
    return out


def smoke_v12():
    """Mechanics of the three-row path, after the bind check of ``sampler2_ta_v1`` showed that finished grids cannot say
    whether equal pushes give the package's generation (the sampler is chaotic): one development reply and one message
    of 15-25 s a language in the Part 2 speaker's voice, one seed; A, and both pushes at 2.0 through the loop (X22).
    The bind stage of this table compares the two paths at the first step and against a control (``split_parity``)."""
    d, out = "smoke_v12", []
    for lang in ("ta", "hi"):
        for case in _cases(f"{lang}_v1", ids={f"{lang}05", f"{lang}_mid1"}):
            h = C.handoff(case)
            out += [reply(d, case, "A", "current", PART2_VOICE[lang], 0, h), split_reply(d, case, h, PART2_VOICE[lang], 0, "X22")]
    return out


def grid_confirm_ta_v3():
    """The held-out round of the seventh stage, Tamil: the fourth fresh replies (``*_v6``), the Part 2 speaker's voice
    and the FLEURS control, three seeds: A, the carried plan, the candidate H4 (step 2's rule kept it), and the setting
    step 2 carried for the Part 2 speaker, X41 (the push towards the text at 4.0, towards the prompt at 1.0)."""
    d, lang = "grid_confirm_ta_v3", "ta"
    voices_ = (PART2_VOICE[lang], f"fleurs_{lang}")
    out = []
    for voice in voices_:
        out += calibration(d, lang, voice)
    return out + remedy(d, f"{lang}_v6", voices_, kinds=("fact", "control", "medium"),
                        arms=lambda d_, case, h, voice, rep: grid_arms(d_, case, h, voice, rep, ("H4",)) + [split_reply(d_, case, h, voice, rep, "X41")])


def splitslow_confirm_ta_v1():
    """The held-out test of the setting step 2 carried for the slow prompt, X20 (no push towards the prompt): the
    fourth fresh single replies (``ta_v6``) in the three held-out slow Tamil voices, three seeds, A and X20."""
    d = "splitslow_confirm_ta_v1"
    return remedy(d, "ta_v6", HELD_OUT_SLOW["ta"], kinds=("fact", "control"),
                  arms=lambda d_, case, h, voice, rep: [reply(d_, case, "A", "current", voice, rep, h), split_reply(d_, case, h, voice, rep, "X20")])


def sampler3_v1():
    """Step 3 of the seventh stage: the Hindi pilot of the two pushes set apart (the development replies, three seeds;
    the Part 2 speaker's voice: A, the plan, X42, X41, X24 and the equal-push control X22; the slow development
    prompt: A, X21, X20, X41, X22), and in Tamil the short held silences with the push of X41 (H4X41) beside A, the
    plan and H4 in the Part 2 speaker's voice, after that voice's calibration clips."""
    d, out = "sampler3_v1", []
    fast, slow = PART2_VOICE["hi"], PROMPT_PILOT["hi"][0]
    out += remedy(d, "hi_v1", (fast,), kinds=("fact", "control", "medium"),
                  arms=lambda d_, case, h, voice, rep: [reply(d_, case, "A", "current", voice, rep, h),
                                                        reply(d_, case, "Fj", "joined", voice, rep, h, segments=carried_plan(h, "hi"))]
                  + [split_reply(d_, case, h, voice, rep, arm) for arm in ("X42", "X41", "X24", "X22")])
    out += remedy(d, "hi_v1", (slow,), kinds=("fact", "control"),
                  arms=lambda d_, case, h, voice, rep: [reply(d_, case, "A", "current", voice, rep, h)]
                  + [split_reply(d_, case, h, voice, rep, arm) for arm in ("X21", "X20", "X41", "X22")])
    out += calibration(d, "ta", PART2_VOICE["ta"])
    out += remedy(d, "ta_v1", (PART2_VOICE["ta"],), kinds=("fact", "control", "medium"),
                  arms=lambda d_, case, h, voice, rep: grid_arms(d_, case, h, voice, rep, ("H4", "H4X41")))
    return whole_if_single(out)


def grid_confirm_hi_v3():
    """The held-out round of the seventh stage, Hindi: the fourth fresh replies (``*_v6``), the Part 2 speaker's voice
    and the FLEURS control, three seeds: A, the carried plan, H3 and the candidate H4."""
    return grid_held_out("grid_confirm_hi_v3", "hi", ("H3", "H4"), cases="v6")


def sampler_ta_v1():
    return sampler_pilot("sampler_ta_v1", "ta")


def sampler_hi_v1():
    return sampler_pilot("sampler_hi_v1", "hi")


def gridslow_ta_v1():
    return slow_grid("gridslow_ta_v1", "ta")


def gridslow_hi_v1():
    return slow_grid("gridslow_hi_v1", "hi")


def grid_ta_v1():
    return grid_pilot("grid_ta_v1", "ta")


def grid_ta_v1b():
    """The pilot's supplement: the same replies, voices and seeds with A, the plan, H3 again and H6."""
    return grid_pilot("grid_ta_v1b", "ta", arms=("H3", "H6"))


def grid_hi_v1b():
    return grid_pilot("grid_hi_v1b", "hi", arms=("H3", "H6"))


def grid_hi_v1():
    return grid_pilot("grid_hi_v1", "hi")


REPAIR_SEEDS = 2


def repair_v1():
    """Step 5 of the sixth stage: the clips of ``repairs_v1.json`` (current-handoff and held-silence clips of the
    pilot whose transcript misses a fact; ``repair_plan.py``), each mended twice with its own new seed:
      R1   the frames of the phrase that holds the missed fact emptied and filled again, every other frame held
      R2   the same with room: as many frames there as the words would get as a call of their own, when that is more
      N    for a current-handoff clip: the whole reply once more in one call (what a voice system does today)
    A repeat is numbered 10 * (the mended clip's repeat + 1) + n, so every arm of a cell shares one seed."""
    d, out = "repair_v1", []
    for r in json.loads((HERE / "repairs_v1.json").read_text(encoding="utf-8")):
        case = next(dict(c, _set=r["cases"]) for c in C.load(r["cases"]) if c["id"] == r["case"])
        h = C.handoff(case)
        policy = "current" if r["arm"] == "A" else "joined"            # the text the mended clip was generated from
        for n in range(REPAIR_SEEDS):
            rep = 10 * (r["rep"] + 1) + n
            base = {"mode": "repair", "run": r["run"], "clip": r["clip"], "of": r["arm"]}
            name = lambda arm, r=r: arm if r["arm"] == "A" else f"{arm}h"   # R1h, R2h: a held-silence clip mended
            out.append(reply(d, case, name("R1"), policy, r["voice"], rep, h, grid=dict(base, spans=[[a, b, b - a] for a, b, _ in r["spans"]])))
            out.append(reply(d, case, name("R2"), policy, r["voice"], rep, h, grid=dict(base, spans=[list(x) for x in r["spans"]])))
            if r["arm"] == "A":
                out.append(reply(d, case, "N", policy, r["voice"], rep, h))
    return out


def smoke_v8():
    """The edited-prompt path. Every slow prompt and both controls once with A and At on one development reply (what
    the tightening takes out of each prompt is then in bind.json), and all six arms on a reply and a 15-25 s message
    in the slow development prompt of each language. No held-out reply."""
    out = []
    for lang in ("ta", "hi"):
        for case in _cases(f"{lang}_v1", ids={f"{lang}05", f"{lang}_mid1"}):
            h = C.handoff(case)
            out += remedy5_arms("smoke_v8", case, h, PROMPT_PILOT[lang][0], 0)
            if case["kind"] != "medium":
                for voice in (PROMPT_PILOT[lang][1],) + HELD_OUT_SLOW[lang]:
                    out += [r for r in remedy5_arms("smoke_v8", case, h, voice, 0) if r["arm"] in ("A", "At")]
    return out


def smoke_v5():
    """The confirmation path on the voices it adds: one development reply in each new voice (binding and one phrase
    plan) and the known-boundary clips of one reply in one new voice. No held-out reply: none of the confirmation's
    audio may exist before the arm it judges is fixed."""
    out = []
    for lang, cid, voices_ in (("ta", "ta03", ("v3_gu_female_en_ta", "v3_gu_male_en_ta", "v3_bn_male_bn_ta")),
                               ("hi", "hi03", ("v3_gu_female_en_hi", "v3_gu_male_en_hi", "v3_bn_male_bn_hi"))):
        for case in _cases(f"{lang}_v1", ids={cid}):
            h = C.handoff(case)
            for voice in voices_:
                out += [r for r in remedy2_arms("smoke_v5", case, h, voice, 0) if r["arm"] in ("A", "Fj")]
            out += validation("smoke_v5", case, h, voices_[0], gaps=(0.0, 0.40))
    return out


ANCHOR_FAST, ANCHOR_GRID, ANCHOR_CONTROL = ("X42", "V22", "V42", "V62", "V82"), ("H4X42", "H4V42", "H4V62"), ("X42", "V42", "V62")
ANCHOR_SLOW, ANCHOR_SLOWFIX = ("X42", "V42", "V62"), ("HtX42", "AtV42", "HtV42")


def anchor_fast(d, lang, control_skip=()):
    """The ninth stage in the Part 2 speaker's voice and the FLEURS control (README): development replies, three seeds,
    single replies and the 15-25 s messages. The Part 2 speaker (its calibration clips first): A, the carried plan,
    ``ANCHOR_GRID`` and ``ANCHOR_FAST``; the FLEURS control: A, the carried plan (F1 is read against it) and
    ``ANCHOR_CONTROL``."""
    fast, control = PART2_VOICE[lang], PROMPT_PILOT[lang][1]
    out = calibration(d, lang, fast)
    out += remedy(d, f"{lang}_v1", (fast,), kinds=("fact", "control", "medium"),
                  arms=lambda d_, case, h, v, rep: grid_arms(d_, case, h, v, rep, ANCHOR_GRID)
                  + [split_reply(d_, case, h, v, rep, a) for a in ANCHOR_FAST])
    out += remedy(d, f"{lang}_v1", (control,), kinds=("fact", "control", "medium"),
                  arms=lambda d_, case, h, v, rep: [] if case["id"] in control_skip else
                  [reply(d_, case, "A", "current", v, rep, h), reply(d_, case, CARRIED[lang], "joined", v, rep, h, segments=carried_plan(h, lang))]
                  + [split_reply(d_, case, h, v, rep, a) for a in ANCHOR_CONTROL])
    return whole_if_single(out)


def anchor_slow(d, lang):
    """The ninth stage in the slow development prompt: single development replies, three seeds, calibration clips
    under both prompts; A, the plan under the tightened prompt, ``ANCHOR_SLOWFIX`` and ``ANCHOR_SLOW``."""
    voice = PROMPT_PILOT[lang][0]
    out = calibration(d, lang, voice) + calibration(d, lang, voice, TIGHT)
    return out + remedy(d, f"{lang}_v1", (voice,), kinds=("fact", "control"),
                        arms=lambda d_, case, h, v, rep: whole_if_single(slowfix_arms(d_, case, h, v, rep, ANCHOR_SLOWFIX)
                                                                         + [split_reply(d_, case, h, v, rep, a) for a in ANCHOR_SLOW]))


def anchor_fast_ta_v1():
    return anchor_fast("anchor_fast_ta_v1", "ta")


def anchor_fast_hi_v1():
    return anchor_fast("anchor_fast_hi_v1", "hi")


def anchor_fast_hi_v2():
    """``anchor_fast_hi_v1`` less one message in the FLEURS control: under that prompt ``hi_mid3`` runs past the 30 s
    the package generates in one piece (32 s by its length rule; ``prosody_hi_anchor_fast_01`` stopped there)."""
    return anchor_fast("anchor_fast_hi_v2", "hi", control_skip=("hi_mid3",))


def anchor_slow_ta_v1():
    return anchor_slow("anchor_slow_ta_v1", "ta")


def anchor_slow_hi_v1():
    return anchor_slow("anchor_slow_hi_v1", "hi")


ROOM = {"ta": ("H4Lc41", "H4X42", "H4Lc41r", "H4X42r"), "hi": ("H4X42", "H4X42r")}
ROOM_SETS = {"ta": ("ta_v1", "ta_v6", "ta_v7"), "hi": ("hi_v1", "hi_v6")}      # read before; development material here


def room(d, lang):
    """The ninth stage's second line (README): the architecture with the one call's own frames for its speech. The
    Part 2 speaker, three seeds, single replies and the 15-25 s messages of ``ROOM_SETS`` (calibration clips first):
    A, the carried plan and ``ROOM``."""
    voice = PART2_VOICE[lang]
    out = calibration(d, lang, voice)
    for name in ROOM_SETS[lang]:
        out += remedy(d, name, (voice,), kinds=("fact", "control", "medium"),
                      arms=lambda d_, case, h, v, rep: grid_arms(d_, case, h, v, rep, ROOM[lang]))
    return out


def room_ta_v1():
    return room("room_ta_v1", "ta")


def room_hi_v1():
    return room("room_hi_v1", "hi")


def anchor_choice() -> dict:
    """What the ninth stage's pilots carried, per language (``anchor_choice.json``, written once the rules have chosen
    and before any audio of ``cases_*_v8``): {lang: {one_call: [...], architecture: [...], slow: arm | null}}; the
    one-call list may hold X42 beside a voice-anchored arm, as the reference of N1 on unread replies."""
    path = HERE / "anchor_choice.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def anchor_confirm(lang):
    c = anchor_choice().get(lang) or {}
    return layer_held_out(f"anchor_confirm_{lang}_v1", lang, c.get("one_call"), c.get("architecture"), cases_=f"{lang}_v8")


def anchor_confirm_room(lang):
    """The room line's carried arm on the ninth stage's fresh replies, as a supplement to ``anchor_confirm`` (whose run
    had started when the room line was read): the same replies, seeds and voices; A, the plan and the room arm."""
    c = anchor_choice().get(lang) or {}
    return layer_held_out(f"anchor_confirm_{lang}_v1b", lang, architecture=c.get("room_architecture"), cases_=f"{lang}_v8")


def anchor_confirm_ta_v1b():
    return anchor_confirm_room("ta")


def ninth_choice() -> dict:
    """The arms of the ninth stage's rounds on the seventh fresh replies (``ninth_choice.json``, written before any of
    their audio)."""
    path = HERE / "ninth_choice.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def ninth_confirm(lang):
    c = ninth_choice().get(lang) or {}
    return layer_held_out(f"ninth_confirm_{lang}_v1", lang, c.get("one_call"), c.get("architecture"), cases_=f"{lang}_v9")


def ninth_confirm_slow(lang):
    c = ninth_choice().get(lang) or {}
    return layer_held_out(f"ninth_confirm_slow_{lang}_v1", lang, slow=c.get("slow"), cases_=f"{lang}_v9")


def tenth_choice() -> dict:
    """The slow arm the seventh line carried, per language (``tenth_choice.json``, written before any audio of
    ``cases_*_v10``)."""
    path = HERE / "tenth_choice.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def tenth_confirm_slow(lang):
    c = tenth_choice().get(lang) or {}
    return layer_held_out(f"tenth_confirm_slow_{lang}_v1", lang, slow=c.get("slow"), cases_=f"{lang}_v10")


def tenth_confirm_slow_ta_v1():
    return tenth_confirm_slow("ta")


def tenth_confirm_slow_hi_v1():
    return tenth_confirm_slow("hi")


def eleventh_confirm_slow(lang):
    """The eighth line's carried arm in the three held-out slow voices on ``cases_*_v11`` (``eleventh_choice.json``)."""
    path = HERE / "eleventh_choice.json"
    c = (json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}).get(lang) or {}
    return layer_held_out(f"eleventh_confirm_slow_{lang}_v1", lang, slow=c.get("slow"), cases_=f"{lang}_v11")


def eleventh_confirm_slow_ta_v1():
    return eleventh_confirm_slow("ta")


def eleventh_confirm_slow_hi_v1():
    return eleventh_confirm_slow("hi")


def replicate_choice() -> dict:
    path = HERE / "replicate_choice.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def replicate(lang):
    """The replication round (README): the recommended one-call and sentence arms, unchanged, on ``cases_*_v12``."""
    c = replicate_choice().get(lang) or {}
    return layer_held_out(f"replicate_{lang}_v1", lang, c.get("one_call"), c.get("architecture"), cases_=f"{lang}_v12")


def replicate_slow(lang):
    c = replicate_choice().get(lang) or {}
    return layer_held_out(f"replicate_slow_{lang}_v1", lang, slow=c.get("slow"), cases_=f"{lang}_v12")


def replicate_ta_v1():
    return replicate("ta")


def replicate_hi_v1():
    return replicate("hi")


def replicate_slow_ta_v1():
    return replicate_slow("ta")


def replicate_slow_hi_v1():
    return replicate_slow("hi")


def ninth_confirm_hi_v1b():
    """The fourth line's carried arm on the seventh fresh Hindi replies, as a supplement to ``ninth_confirm_hi_v1`` (its
    run had finished, unread, when the line was read): the same replies, seeds and voices."""
    c = ninth_choice().get("hi") or {}
    return layer_held_out("ninth_confirm_hi_v1b", "hi", architecture=c.get("voicegen_architecture"), cases_="hi_v9")


def ninth_confirm_ta_v1():
    return ninth_confirm("ta")


def ninth_confirm_slow_ta_v1():
    return ninth_confirm_slow("ta")


def ninth_confirm_hi_v1():
    return ninth_confirm("hi")


def ninth_confirm_slow_hi_v1():
    return ninth_confirm_slow("hi")


def anchor_confirm_slow(lang):
    c = anchor_choice().get(lang) or {}
    return layer_held_out(f"anchor_confirm_slow_{lang}_v1", lang, slow=c.get("slow"), cases_=f"{lang}_v8")


def anchor_confirm_ta_v1():
    return anchor_confirm("ta")


def anchor_confirm_hi_v1():
    return anchor_confirm("hi")


def anchor_confirm_slow_ta_v1():
    return anchor_confirm_slow("ta")


def anchor_confirm_slow_hi_v1():
    return anchor_confirm_slow("hi")


FIRST_CAP_ARMS = ("H4X42", "S4X42", "S4X42c", "S4X42p")


def firstcap(d, lang):
    """The sentence line's follow-up (README): the sentence pilot's replies and seeds, the Part 2 speaker (calibration
    clips first): A, the plan, H4X42, S4X42 (the pilot's clips again) and S4X42c."""
    voice = PART2_VOICE[lang]
    arms = lambda d_, case, h, v, rep: grid_arms(d_, case, h, v, rep, FIRST_CAP_ARMS)
    out = calibration(d, lang, voice) + remedy(d, f"{lang}_v1", (voice,), kinds=("fact", "control", "medium"), arms=arms)
    for name in ("v2", "v3", "v5"):
        out += remedy(d, f"{lang}_{name}", (voice,), kinds=("medium",), arms=arms)
    return out


def voicegen(d, lang):
    """The ninth stage's fourth line (README): the sentence pilot's replies and seeds. The Part 2 speaker (calibration
    first): A, the plan, H4X42 (the reference of L), S4X42p and S4V42p; the FLEURS control (its own calibration
    clips): A, the plan, S4X42p and S4V42p."""
    fast, control = PART2_VOICE[lang], PROMPT_PILOT[lang][1]
    out = calibration(d, lang, fast) + calibration(d, lang, control)
    for voice, arms in ((fast, ("H4X42", "S4X42p", "S4V42p")), (control, ("S4X42p", "S4V42p"))):
        made = lambda d_, case, h, v, rep, arms=arms: grid_arms(d_, case, h, v, rep, arms)
        out += remedy(d, f"{lang}_v1", (voice,), kinds=("fact", "control", "medium"), arms=made)
        for name in ("v2", "v3", "v5"):
            out += remedy(d, f"{lang}_{name}", (voice,), kinds=("medium",), arms=made)
    return out


SENTROOM_ARMS = ("H4X42", "H4Lc41r", "S4X42p", "S4X42pr", "S4Lc41pr")


def sentroom_ta_v1():
    """The ninth stage's fifth line (README): the room line's Tamil replies and seeds (``cases_ta_v1``, ``_v6``,
    ``_v7``), the Part 2 speaker after its calibration clips: A, the plan, H4X42 (L's reference), H4Lc41r and S4X42p
    (the confirmed and the near arm), and S4X42pr, S4Lc41pr."""
    d, voice = "sentroom_ta_v1", PART2_VOICE["ta"]
    out = calibration(d, "ta", voice)
    for name in ROOM_SETS["ta"]:
        out += remedy(d, name, (voice,), kinds=("fact", "control", "medium"), arms=lambda d_, case, h, v, rep: grid_arms(d_, case, h, v, rep, SENTROOM_ARMS))
    return out


SOFT_ARMS = ("Ht", "HtX42", "HtY421", "Hs", "HsX42", "HsY421")


def softslow(d, lang):
    """The ninth stage's sixth line (README): the slow development prompt, single development replies, three seeds,
    calibration clips under the prompt as served, tightened and softly tightened: A, the plan under the tightened
    prompt, ``SOFT_ARMS``."""
    voice = PROMPT_PILOT[lang][0]
    out = calibration(d, lang, voice) + calibration(d, lang, voice, TIGHT) + calibration(d, lang, voice, SOFT)
    return out + remedy(d, f"{lang}_v1", (voice,), kinds=("fact", "control"),
                        arms=lambda d_, case, h, v, rep: slowfix_arms(d_, case, h, v, rep, SOFT_ARMS))


TWOPROMPT_ARMS = ("Ht", "HtX42", "HtY421", "HtW421", "HtW422")


def twoprompt(d, lang):
    """The ninth stage's seventh line (README): the slow development prompt, single development replies, three seeds,
    calibration clips under the prompt as served and tightened: A, the plan under the tightened prompt,
    ``TWOPROMPT_ARMS``."""
    voice = PROMPT_PILOT[lang][0]
    out = calibration(d, lang, voice) + calibration(d, lang, voice, TIGHT)
    return out + remedy(d, f"{lang}_v1", (voice,), kinds=("fact", "control"),
                        arms=lambda d_, case, h, v, rep: slowfix_arms(d_, case, h, v, rep, TWOPROMPT_ARMS))


PROMPTUP_ARMS = ("HtW421", "HtW431", "HtW331")


def promptup_ta_v1():
    """The ninth stage's eighth line (README): the Tamil slow development prompt, single development replies, three
    seeds, calibration under both prompts: A, the plan under the tightened prompt, ``PROMPTUP_ARMS``."""
    d, voice = "promptup_ta_v1", PROMPT_PILOT["ta"][0]
    out = calibration(d, "ta", voice) + calibration(d, "ta", voice, TIGHT)
    return out + remedy(d, "ta_v1", (voice,), kinds=("fact", "control"),
                        arms=lambda d_, case, h, v, rep: slowfix_arms(d_, case, h, v, rep, PROMPTUP_ARMS))


def promptup_hi_v1():
    """The eighth line in Hindi: the Hindi slow development prompt, as ``promptup_ta_v1``."""
    d, voice = "promptup_hi_v1", PROMPT_PILOT["hi"][0]
    out = calibration(d, "hi", voice) + calibration(d, "hi", voice, TIGHT)
    return out + remedy(d, "hi_v1", (voice,), kinds=("fact", "control"),
                        arms=lambda d_, case, h, v, rep: slowfix_arms(d_, case, h, v, rep, PROMPTUP_ARMS))


def twoprompt_ta_v1():
    return twoprompt("twoprompt_ta_v1", "ta")


def twoprompt_hi_v1():
    return twoprompt("twoprompt_hi_v1", "hi")


def smoke_v18():
    """Mechanics of the push towards the voice alone from the prompt as served under a tightened prompt: one
    development reply a language in the slow development prompt, one seed: A, the plan, Ht and HtW422 (calibration
    under both prompts). The bind stage runs ``split_parity(anchor="both_served")``."""
    d, out = "smoke_v18", []
    for lang in ("ta", "hi"):
        voice = PROMPT_PILOT[lang][0]
        out += calibration(d, lang, voice) + calibration(d, lang, voice, TIGHT)
        for case in _cases(f"{lang}_v1", ids={f"{lang}05"}):
            out += slowfix_arms(d, case, C.handoff(case), voice, 0, ("Ht", "HtW422"))
    return out


def softslow_ta_v1():
    return softslow("softslow_ta_v1", "ta")


SLOWSENT_ARMS = ("Ht", "HtW331", "StW331p", "StW331pm")


def slowsent(d, lang, arms_=SLOWSENT_ARMS):
    """The ninth stage's tenth line (README): the slow development prompt, calibration under both prompts; the
    development replies (single and 15-25 s) and the 15-25 s messages of ``cases_*_v2``, ``_v3`` and ``_v5`` (the
    sentence pilot's), three seeds: A, the plan under the tightened prompt, ``arms_`` (HtW331 is L's reference)."""
    voice = PROMPT_PILOT[lang][0]
    arms = lambda d_, case, h, v, rep: slowfix_arms(d_, case, h, v, rep, arms_)
    out = calibration(d, lang, voice) + calibration(d, lang, voice, TIGHT)
    out += remedy(d, f"{lang}_v1", (voice,), kinds=("fact", "control", "medium"), arms=arms)
    for name in ("v2", "v3", "v5"):
        out += remedy(d, f"{lang}_{name}", (voice,), kinds=("medium",), arms=arms)
    return out


def sentslow_ta_v1():
    return slowsent("sentslow_ta_v1", "ta")


def sentslow_hi_v1():
    return slowsent("sentslow_hi_v1", "hi")


def smoke_v19():
    """Mechanics of the slow arrangement one call per sentence: in the slow development prompt, one development single
    reply and one 15-25 s message a language, one seed: A, the plan under the tightened prompt, ``SLOWSENT_ARMS``."""
    d, out = "smoke_v19", []
    for lang in ("ta", "hi"):
        voice = PROMPT_PILOT[lang][0]
        out += calibration(d, lang, voice) + calibration(d, lang, voice, TIGHT)
        single = [c for c in _cases(f"{lang}_v1", kinds={"fact"}) if len(carried_plan(C.handoff(c), lang)) > 1][:1]
        medium = _cases(f"{lang}_v1", kinds={"medium"})[:1]
        for case in single + medium:
            out += slowfix_arms(d, case, C.handoff(case), voice, 0, SLOWSENT_ARMS)
    return out


CARRY_ARMS = ("H4X42", "S4X42pr", "S4X42pm", "S4X42prk", "S4X42pmk")
CARRY_SLOW_ARMS = ("HtW331", "StW331p", "StW331pm", "StW331pk", "StW331pmk")


def carry_ta_v1():
    """The ninth stage's eleventh line (README), the Part 2 speaker: the ninth line's replies and seeds (the Tamil
    replies read before), calibration first: A, the plan, ``CARRY_ARMS`` (each carried arm beside its twin without)."""
    d, voice = "carry_ta_v1", PART2_VOICE["ta"]
    out = calibration(d, "ta", voice)
    for name in ("ta_v1", "ta_v6", "ta_v7", "ta_v8", "ta_v12"):
        out += remedy(d, name, (voice,), kinds=("fact", "control", "medium"), arms=lambda d_, case, h, v, rep: grid_arms(d_, case, h, v, rep, CARRY_ARMS))
    return out


def carry_slow_ta_v1():
    """The eleventh line, the slow development prompt: the tenth line's replies and seeds: A, the plan under the
    tightened prompt, ``CARRY_SLOW_ARMS``."""
    return slowsent("carry_slow_ta_v1", "ta", CARRY_SLOW_ARMS)


SERVED_ARMS = ("HtW331", "HtW331c", "StW331pk", "StW331pkc")


def served(d, lang):
    """The ninth stage's twelfth line (README): the slow development prompt, calibration under both prompts; the read
    replies whose codes the slow arrangements lost (``cases_*_v13``, ``_v14``), single and 15-25 s, three seeds: A,
    the plan under the tightened prompt, ``SERVED_ARMS`` (each floored arm beside its twin without the floor)."""
    voice = PROMPT_PILOT[lang][0]
    arms = lambda d_, case, h, v, rep: slowfix_arms(d_, case, h, v, rep, SERVED_ARMS)
    out = calibration(d, lang, voice) + calibration(d, lang, voice, TIGHT)
    for name in (f"{lang}_v13", f"{lang}_v14"):
        out += remedy(d, name, (voice,), kinds=("fact", "control", "medium"), arms=arms)
    return out


def served_choice() -> dict:
    path = HERE / "served_choice.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def served_confirm(lang):
    """The twelfth line's round (README): HtW331, the twin without the floor and the carried arm in the three held-out
    slow voices on the language's fresh replies (``served_choice.json``). Nothing if nothing was carried."""
    c = served_choice().get(lang) or {}
    arm = c.get("slow_sentence")
    return slowsent_round(f"served_confirm_{lang}_v1", lang, (c["reference"], c["twin"], arm), fresh=c["fresh"]) if arm else []


def served_replicate(lang):
    """The twelfth line's replication (README): the round's arms unchanged (``served_choice.json``) on ``cases_*_v16``."""
    c = served_choice().get(lang) or {}
    return slowsent_round(f"served_replicate_{lang}_v1", lang, (c["reference"], c["twin"], c["slow_sentence"]), fresh=f"{lang}_v16")


def served_replicate_ta_v1():
    return served_replicate("ta")


def served_replicate_hi_v1():
    return served_replicate("hi")


def served_confirm_ta_v1():
    return served_confirm("ta")


def served_confirm_hi_v1():
    return served_confirm("hi")


def served_ta_v1():
    return served("served_ta_v1", "ta")


def served_hi_v1():
    return served("served_hi_v1", "hi")


def smoke_v20():
    """Mechanics of the carried phrase (Tamil): the development message ``ta_mid3`` (four calls, the mobile number
    opening the third), one seed; the Part 2 speaker after calibration: A, the plan, H4X42, S4X42pr, S4X42prk,
    S4X42pmk; the slow development prompt (calibration under both prompts): A, the plan under the tightened prompt,
    HtW331, StW331pm, StW331pmk."""
    d, out = "smoke_v20", []
    fast, slow = PART2_VOICE["ta"], PROMPT_PILOT["ta"][0]
    out += calibration(d, "ta", fast) + calibration(d, "ta", slow) + calibration(d, "ta", slow, TIGHT)
    for case in _cases("ta_v1", ids={"ta_mid3"}):
        h = C.handoff(case)
        out += grid_arms(d, case, h, fast, 0, ("H4X42", "S4X42pr", "S4X42prk", "S4X42pmk"))
        out += slowfix_arms(d, case, h, slow, 0, ("HtW331", "StW331pm", "StW331pmk"))
    return out


def sentslow_choice() -> dict:
    """What the tenth line carried, per language (``sentslow_choice.json``, written once the pilot was read and before
    any audio of the round's fresh replies): {lang: {slow_sentence: arm | null, reference: "HtW331"}}."""
    path = HERE / "sentslow_choice.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


SENTSLOW_FRESH = {"ta": "ta_v14", "hi": "hi_v13"}                   # fresh replies with eight 15-25 s messages each


def slowsent_round(d, lang, arms, fresh=None):
    """A slow round with messages: ``arms`` (HtW331, M1's and L's reference, first) in the three held-out slow voices,
    on ``fresh`` (default ``SENTSLOW_FRESH``; single replies and 15-25 s messages), three seeds, calibration
    (development replies) under both prompts first."""
    out = []
    for voice in HELD_OUT_SLOW[lang]:
        out += calibration(d, lang, voice) + calibration(d, lang, voice, TIGHT)
    return out + remedy(d, fresh or SENTSLOW_FRESH[lang], HELD_OUT_SLOW[lang], kinds=("fact", "control", "medium"),
                        arms=lambda d_, case, h, v, rep: slowfix_arms(d_, case, h, v, rep, tuple(arms)))


def sentslow_confirm(lang):
    """The tenth line's round (README): the arm the pilot carried in a language and HtW331. Nothing when the pilot
    carried nothing."""
    c = sentslow_choice().get(lang) or {}
    arm = c.get("slow_sentence")
    return slowsent_round(f"sentslow_confirm_{lang}_v1", lang, (c["reference"], arm)) if arm else []


def sentslow_replicate_hi_v1():
    """The tenth line's Hindi replication (README): StW331pm, unchanged, and HtW331 on ``cases_hi_v14``."""
    c = sentslow_choice().get("hi") or {}
    return slowsent_round("sentslow_replicate_hi_v1", "hi", (c["reference"], c["slow_sentence"]), fresh="hi_v14")


def carry_choice() -> dict:
    """What the eleventh line carried (``carry_choice.json``, written once its pilots were read and before any audio of
    the rounds' fresh replies): {"ta": {slow_sentence: arm | null, architecture: [...] | null, ...}}."""
    path = HERE / "carry_choice.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def carry_confirm_slow_ta_v1():
    """The eleventh line's Tamil slow round on ``cases_ta_v14``: the carried arm and HtW331. Nothing if none was carried."""
    c = carry_choice().get("ta") or {}
    arm = c.get("slow_sentence")
    return slowsent_round("carry_confirm_slow_ta_v1", "ta", ("HtW331", arm)) if arm else []


def carry_confirm_ta_v1():
    """The eleventh line's supplement to the Tamil round on ``cases_ta_v13`` (frozen before any clip of that round is
    read): the Part 2 speaker and the FLEURS control, A, the plan and ``architecture`` (the carried arm, its twin
    for J and H4X42 for L; the same seeds as the round). Nothing if no arm was carried."""
    c = carry_choice().get("ta") or {}
    return layer_held_out("carry_confirm_ta_v1", "ta", architecture=c.get("architecture"), cases_="ta_v13") if c.get("architecture") else []


def sentslow_confirm_hi_v1():
    return sentslow_confirm("hi")


MIDROOM_ARMS = ("H4X42", "S4X42p", "S4X42pr", "S4X42pm")


def midroom_ta_v1():
    """The ninth stage's ninth line (README): the Tamil replies read before (``cases_ta_v1``, ``_v6``, ``_v7``, ``_v8``,
    ``_v12``), the Part 2 speaker after calibration: A, the plan, H4X42 (L's reference), S4X42p, S4X42pr, S4X42pm."""
    d, voice = "midroom_ta_v1", PART2_VOICE["ta"]
    out = calibration(d, "ta", voice)
    for name in ("ta_v1", "ta_v6", "ta_v7", "ta_v8", "ta_v12"):
        out += remedy(d, name, (voice,), kinds=("fact", "control", "medium"), arms=lambda d_, case, h, v, rep: grid_arms(d_, case, h, v, rep, MIDROOM_ARMS))
    return out


def midroom_choice() -> dict:
    """What the Tamil round on ``cases_ta_v13`` judges (``midroom_choice.json``, written once the ninth line's pilot was
    read and before any audio of those replies): {lang: {architecture: [...], judged_architecture: [...]}}."""
    path = HERE / "midroom_choice.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def midroom_confirm_ta_v1():
    """The Tamil round on ``cases_ta_v13`` (README): the Part 2 speaker and the FLEURS control, three seeds, A, the
    plan and the round's architecture arms (H4X42 among them as L's reference)."""
    c = midroom_choice().get("ta") or {}
    return layer_held_out("midroom_confirm_ta_v1", "ta", architecture=c.get("architecture"), cases_="ta_v13")


def voicegen_ta_v1():
    return voicegen("voicegen_ta_v1", "ta")


def voicegen_hi_v1():
    return voicegen("voicegen_hi_v1", "hi")


def firstcap_ta_v1():
    return firstcap("firstcap_ta_v1", "ta")


def firstcap_hi_v1():
    return firstcap("firstcap_hi_v1", "hi")


BOOST_FAST, BOOST_GRID = ("X42", "Y420", "Y4205", "Y421", "Y422"), ("H4X42", "H4Y4205", "H4Y421", "H4Y422")
BOOST_CONTROL, BOOST_SLOWFIX = ("X42", "Y4205", "Y421", "Y422"), ("HtX42", "HtY4205", "HtY421", "HtY422")


def boost(d, lang, control_skip=()):
    """The ninth stage's third line (README): development replies, three seeds. The Part 2 speaker (calibration clips
    first; single replies and the 15-25 s messages): A, the plan, ``BOOST_GRID`` and ``BOOST_FAST`` (Y420 is the
    four-row control); the FLEURS control (same replies, less ``control_skip``): A, the plan and ``BOOST_CONTROL``;
    the slow development prompt (single replies, calibration under both prompts): A, the plan under the tightened
    prompt and ``BOOST_SLOWFIX``."""
    fast, slow, control = PART2_VOICE[lang], PROMPT_PILOT[lang][0], PROMPT_PILOT[lang][1]
    plan = lambda d_, case, h, v, rep: reply(d_, case, CARRIED[lang], "joined", v, rep, h, segments=carried_plan(h, lang))
    out = calibration(d, lang, fast) + calibration(d, lang, slow) + calibration(d, lang, slow, TIGHT)
    out += remedy(d, f"{lang}_v1", (fast,), kinds=("fact", "control", "medium"),
                  arms=lambda d_, case, h, v, rep: grid_arms(d_, case, h, v, rep, BOOST_GRID) + [split_reply(d_, case, h, v, rep, a) for a in BOOST_FAST])
    out += remedy(d, f"{lang}_v1", (control,), kinds=("fact", "control", "medium"),
                  arms=lambda d_, case, h, v, rep: [] if case["id"] in control_skip else
                  [reply(d_, case, "A", "current", v, rep, h), plan(d_, case, h, v, rep)] + [split_reply(d_, case, h, v, rep, a) for a in BOOST_CONTROL])
    out += remedy(d, f"{lang}_v1", (slow,), kinds=("fact", "control"),
                  arms=lambda d_, case, h, v, rep: slowfix_arms(d_, case, h, v, rep, BOOST_SLOWFIX))
    return whole_if_single(out)


def boost_ta_v1():
    return boost("boost_ta_v1", "ta")


def boost_hi_v1():
    return boost("boost_hi_v1", "hi", control_skip=("hi_mid3",))


def smoke_v17():
    """Mechanics of the four-row split: one development reply and one 15-25 s message a language in the Part 2 speaker's
    voice, one seed: A, X42, Y420, Y422 and H4Y422 (calibration clips first). The bind stage runs
    ``split_parity(anchor="both")``."""
    d, out = "smoke_v17", []
    for lang in ("ta", "hi"):
        voice = PART2_VOICE[lang]
        out += calibration(d, lang, voice)
        for case in _cases(f"{lang}_v1", ids={f"{lang}05", f"{lang}_mid1"}):
            h = C.handoff(case)
            out += grid_arms(d, case, h, voice, 0, ("H4Y422",)) + [split_reply(d, case, h, voice, 0, arm) for arm in ("X42", "Y420", "Y422")]
    return out


def smoke_v16():
    """Mechanics of the capped first call: two 15-25 s messages a language in the Part 2 speaker's voice, one seed: A,
    the plan, S4X42 and S4X42c (calibration clips first). Read: the first call's planned speech no more than 5 s, every
    phrase spoken, the first audio."""
    d, out = "smoke_v16", []
    for lang in ("ta", "hi"):
        voice = PART2_VOICE[lang]
        out += calibration(d, lang, voice)
        for case in _cases(f"{lang}_v1", ids={f"{lang}_mid1", f"{lang}_mid2"}):
            out += grid_arms(d, case, C.handoff(case), voice, 0, ("S4X42", "S4X42c"))
    return out


def smoke_v15():
    """Mechanics of the one call's room: one development reply and one 15-25 s message a language in the Part 2 speaker's
    voice, one seed: A, the plan, H4X42 and H4X42r (calibration clips first). Read: every grid filled, its speech
    frames equal to A's own length (``grid.total_frames`` less the holds), no held silence written over."""
    d, out = "smoke_v15", []
    for lang in ("ta", "hi"):
        voice = PART2_VOICE[lang]
        out += calibration(d, lang, voice)
        for case in _cases(f"{lang}_v1", ids={f"{lang}05", f"{lang}_mid1"}):
            out += grid_arms(d, case, C.handoff(case), voice, 0, ("H4X42", "H4X42r"))
    return out


def smoke_v14():
    """Mechanics of the voice-anchored order: one development reply and one 15-25 s message a language in the Part 2
    speaker's voice, one seed: A, V22, V42 and H4V42 (its calibration clips first). The bind stage runs
    ``split_parity(anchor="voice")``."""
    d, out = "smoke_v14", []
    for lang in ("ta", "hi"):
        voice = PART2_VOICE[lang]
        out += calibration(d, lang, voice)
        for case in _cases(f"{lang}_v1", ids={f"{lang}05", f"{lang}_mid1"}):
            h = C.handoff(case)
            out += grid_arms(d, case, h, voice, 0, ("H4V42",)) + [split_reply(d, case, h, voice, 0, arm) for arm in ("V22", "V42")]
    return out


DESIGNS = {"smoke_v1": smoke_v1, "smoke_v2": smoke_v2, "smoke_v3": smoke_v3, "smoke_v4": smoke_v4, "smoke_v5": smoke_v5, "diag_ta_v1": diag_ta_v1,
               "diag_hi_v1": diag_hi_v1, "remedy_ta_v1": remedy_ta_v1, "remedy_hi_v1": remedy_hi_v1, "remedy_ta_v2": remedy_ta_v2,
               "remedy_hi_v2": remedy_hi_v2, "smoke_v6": smoke_v6, "smoke_v7": smoke_v7, "remedy_ta_v3": remedy_ta_v3, "remedy_hi_v3": remedy_hi_v3, "confirm_ta_v2a": confirm_ta_v2a, "confirm_ta_v2b": confirm_ta_v2b,
               "confirm_hi_v2a": confirm_hi_v2a, "confirm_hi_v2b": confirm_hi_v2b, "smoke_v8": smoke_v8, "remedy_ta_v4": remedy_ta_v4, "remedy_hi_v4": remedy_hi_v4,
               "confirm_ta_v3": confirm_ta_v3, "confirm_hi_v3": confirm_hi_v3, "confirm_ta_v3m": confirm_ta_v3m, "confirm_hi_v3m": confirm_hi_v3m,
               "smoke_v9": smoke_v9, "codes_ta_v1": codes_ta_v1, "codes_hi_v1": codes_hi_v1, "smoke_v10": smoke_v10, "smoke_v11": smoke_v11, "grid_ta_v1": grid_ta_v1, "grid_hi_v1": grid_hi_v1,
               "grid_ta_v1b": grid_ta_v1b, "grid_hi_v1b": grid_hi_v1b, "repair_v1": repair_v1, "gridslow_ta_v1": gridslow_ta_v1, "gridslow_hi_v1": gridslow_hi_v1,
               "gridslow_confirm_ta_v1": gridslow_confirm_ta_v1, "gridslow_confirm_hi_v1": gridslow_confirm_hi_v1,
               "grid_confirm_ta_v1": grid_confirm_ta_v1, "grid_confirm_hi_v1": grid_confirm_hi_v1,
               "grid_confirm_ta_v2": grid_confirm_ta_v2, "grid_confirm_hi_v2": grid_confirm_hi_v2,
               "sampler_ta_v1": sampler_ta_v1, "sampler_hi_v1": sampler_hi_v1,
               "sampler2_ta_v1": sampler2_ta_v1, "grid_confirm_hi_v3": grid_confirm_hi_v3, "smoke_v12": smoke_v12,
               "sampler2b_ta_v1": sampler2b_ta_v1, "grid_confirm_ta_v3": grid_confirm_ta_v3, "splitslow_confirm_ta_v1": splitslow_confirm_ta_v1,
               "sampler3_v1": sampler3_v1, "smoke_v13": smoke_v13, "layer_fast_ta_v1": layer_fast_ta_v1, "layer_fast_hi_v1": layer_fast_hi_v1,
               "layer_slow_ta_v1": layer_slow_ta_v1, "layer_slow_hi_v1": layer_slow_hi_v1, "layer_extra_v1": layer_extra_v1,
               "push_ta_v1": push_ta_v1, "push_hi_v1": push_hi_v1, "slowfix_ta_v1": slowfix_ta_v1, "slowfix_hi_v1": slowfix_hi_v1,
               "sentence_ta_v1": sentence_ta_v1, "sentence_hi_v1": sentence_hi_v1,
               "layer_confirm_ta_v1": layer_confirm_ta_v1, "layer_confirm_hi_v1": layer_confirm_hi_v1,
               "layer_confirm_slow_ta_v1": layer_confirm_slow_ta_v1, "layer_confirm_slow_hi_v1": layer_confirm_slow_hi_v1,
               "smoke_v14": smoke_v14, "anchor_fast_ta_v1": anchor_fast_ta_v1, "anchor_fast_hi_v1": anchor_fast_hi_v1, "anchor_fast_hi_v2": anchor_fast_hi_v2,
               "anchor_slow_ta_v1": anchor_slow_ta_v1, "anchor_slow_hi_v1": anchor_slow_hi_v1, "room_ta_v1": room_ta_v1, "room_hi_v1": room_hi_v1, "smoke_v15": smoke_v15, "smoke_v16": smoke_v16, "smoke_v17": smoke_v17, "boost_ta_v1": boost_ta_v1, "boost_hi_v1": boost_hi_v1, "voicegen_ta_v1": voicegen_ta_v1, "voicegen_hi_v1": voicegen_hi_v1, "sentroom_ta_v1": sentroom_ta_v1, "midroom_ta_v1": midroom_ta_v1, "softslow_ta_v1": softslow_ta_v1, "twoprompt_ta_v1": twoprompt_ta_v1, "twoprompt_hi_v1": twoprompt_hi_v1, "smoke_v18": smoke_v18, "promptup_ta_v1": promptup_ta_v1, "promptup_hi_v1": promptup_hi_v1, "firstcap_ta_v1": firstcap_ta_v1, "firstcap_hi_v1": firstcap_hi_v1,
               "anchor_confirm_ta_v1": anchor_confirm_ta_v1, "anchor_confirm_hi_v1": anchor_confirm_hi_v1, "anchor_confirm_ta_v1b": anchor_confirm_ta_v1b, "ninth_confirm_hi_v1": ninth_confirm_hi_v1, "ninth_confirm_hi_v1b": ninth_confirm_hi_v1b, "tenth_confirm_slow_ta_v1": tenth_confirm_slow_ta_v1, "tenth_confirm_slow_hi_v1": tenth_confirm_slow_hi_v1, "eleventh_confirm_slow_ta_v1": eleventh_confirm_slow_ta_v1, "eleventh_confirm_slow_hi_v1": eleventh_confirm_slow_hi_v1, "replicate_ta_v1": replicate_ta_v1, "replicate_hi_v1": replicate_hi_v1, "replicate_slow_ta_v1": replicate_slow_ta_v1, "replicate_slow_hi_v1": replicate_slow_hi_v1, "ninth_confirm_slow_hi_v1": ninth_confirm_slow_hi_v1, "ninth_confirm_slow_ta_v1": ninth_confirm_slow_ta_v1, "ninth_confirm_ta_v1": ninth_confirm_ta_v1,
               "anchor_confirm_slow_ta_v1": anchor_confirm_slow_ta_v1, "anchor_confirm_slow_hi_v1": anchor_confirm_slow_hi_v1,
               "smoke_v19": smoke_v19, "sentslow_ta_v1": sentslow_ta_v1, "sentslow_hi_v1": sentslow_hi_v1, "sentslow_confirm_hi_v1": sentslow_confirm_hi_v1, "smoke_v20": smoke_v20,
               "carry_ta_v1": carry_ta_v1, "carry_slow_ta_v1": carry_slow_ta_v1, "midroom_confirm_ta_v1": midroom_confirm_ta_v1,
               "carry_confirm_slow_ta_v1": carry_confirm_slow_ta_v1, "carry_confirm_ta_v1": carry_confirm_ta_v1,
               "sentslow_replicate_hi_v1": sentslow_replicate_hi_v1, "served_ta_v1": served_ta_v1, "served_hi_v1": served_hi_v1,
               "served_confirm_ta_v1": served_confirm_ta_v1, "served_confirm_hi_v1": served_confirm_hi_v1,
               "served_replicate_ta_v1": served_replicate_ta_v1, "served_replicate_hi_v1": served_replicate_hi_v1}


EXTENSIONS: dict = {}      # tables of later work (a module registers its own here; ``DESIGNS`` stays the study's frozen set)
EXTENSION_MODULES = ("eval.experiments.prosody_goal.design_goal",)


def load_extensions():
    import importlib
    for mod in EXTENSION_MODULES:
        if importlib.util.find_spec(mod):
            importlib.import_module(mod)
    return EXTENSIONS


def names() -> list[str]:
    return sorted({*DESIGNS, *load_extensions()})


def table(name: str) -> list[dict]:
    if name not in DESIGNS:
        load_extensions()
    rows, first = (DESIGNS.get(name) or EXTENSIONS[name])(), {}
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate request id")
    for r in rows:
        if r["kind"] in ("composite", "calibration"):
            continue
        key = json.dumps([r["voice"], r["seed"], r["text"], r["gen"], r["speed"], r["segments"], r.get("extra_seconds"),
                          r.get("match_segments"), r.get("min_seconds"), r.get("max_seconds"), r.get("max_rate"), r.get("syllables"),
                          r.get("prompt_edit"), r.get("match_prompt"), r.get("served_floor"), r.get("grid"), r.get("l1")]
                         + ([r["gen_language"]] if "gen_language" in r else []),
                         ensure_ascii=False, sort_keys=True)
        if key in first:
            r["same_as"] = first[key]
        else:
            first[key] = r["id"]
    return rows


def digest(rows) -> str:
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def effective_digest(rows) -> str:
    """The digest of what a table asks for: empty optional fields are left out, so an option added for a later arm
    (``None`` in every older row) does not change it and any change to a request does. ``frozen_tables.json`` pins it
    for every table that has been run (``test_design.py``); a job's own ``requests_sha256`` is ``digest`` of the rows
    as the code of its snapshot wrote them."""
    return digest([{k: v for k, v in r.items() if v is not None} for r in rows])


if __name__ == "__main__":
    me = importlib.import_module("eval.experiments.prosody_research.design")      # not this __main__ copy: extensions register into the imported one
    made = me.table(sys.argv[1])
    kinds = {}
    for row in made:
        k = row["kind"] + ("/same" if row.get("same_as") else "")
        kinds[k] = kinds.get(k, 0) + 1
    print(json.dumps({"design": sys.argv[1], "requests": len(made), "kinds": kinds, "sha256": me.digest(made), "effective_sha256": me.effective_digest(made)},
                     indent=1))
