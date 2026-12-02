"""B: the study's best arrangement for each voice type.

A voice prompt's seconds per unit of text weight (``prompt.seconds_per_weight``) says what type the voice is, and the type names
the arrangement. Names are the study's (``eval/experiments/prosody_research/design.py``):

    hi fast   S4X42p     one call per sentence; short silences held at commas, made of the voice's own pause; guidance text 4 /
                         prompt 2; the first call at most 5 s of planned speech and run under the package's own guidance
    ta fast   Pj         one call per phrase (cut at source commas and full stops outside protected groups); fixed silences
                         0.30 s after a comma mark, 0.50 s after a sentence mark; each phrase's length from the package rule
    hi slow   StW331pkc  the tightened prompt (every pause in it cut to 0.10 s); silences held (full length); guidance text 3 /
                         tightened prompt 3 / served voice 1; one call per sentence; first call capped; last phrase of a call
                         carried into the next; a phrase holding a spelled code gets at least the seconds the untightened prompt
                         gives it (the code floor)
    ta slow   HtW331     the tightened prompt; silences held; guidance 3 / 3 / 1; one call for the whole reply

Hindi phrases also get a floor: no fewer seconds than their syllables take at the 75th-percentile native read rate. Tamil phrases
get the package's own length. Neither threshold nor table is a confirmed rule per language (the study's report says so); they are
the current best.
"""
from __future__ import annotations

import dataclasses

from frontend.bridge.plan import NATIVE_RATE_P75

THRESHOLD = 0.070               # seconds per unit of weight: below it the voice is of the fast type
LANGUAGES = ("hi", "ta")


@dataclasses.dataclass(frozen=True)
class Arrangement:
    name: str
    lang: str
    kind: str                           # phrases: a call per phrase | sentences: a call per sentence | hold: one call, holds inside
    tight: bool = False                 # generate under the tightened prompt
    hold: str | None = None             # None | "short" (planned silence less EDGE_S) | "full"
    own_pause: bool = True              # held silences are the voice's own pause (else the codec's digital silence)
    split: tuple | None = None          # guidance (text, prompt) or (text, prompt, voice); None = the package's own two-row guidance
    first_cap_s: float | None = None    # sentences: the first call covers at most this much planned speech
    first_plain: bool | str = False     # sentences: first call without the split (True, or "several": only when a call follows it)
    carry: bool = False                 # sentences: the last phrase of a call is the first phrase of the next (cut off its audio)
    code_floor: bool = False            # a phrase with a spelled code gets no fewer seconds than the served prompt gives it
    floor_rate: float | None = None     # syllables/s: a phrase gets no fewer seconds than its syllables take at this rate


ARRANGEMENTS = {
    "S4X42p": Arrangement("S4X42p", "hi", "sentences", hold="short", split=(4.0, 2.0), first_cap_s=5.0, first_plain=True, floor_rate=NATIVE_RATE_P75["hi"]),
    "Pj": Arrangement("Pj", "ta", "phrases", own_pause=False),
    "StW331pkc": Arrangement("StW331pkc", "hi", "sentences", tight=True, hold="full", split=(3.0, 3.0, 1.0), first_cap_s=5.0,
                             first_plain="several", carry=True, code_floor=True, floor_rate=NATIVE_RATE_P75["hi"]),
    "HtW331": Arrangement("HtW331", "ta", "hold", tight=True, hold="full", split=(3.0, 3.0, 1.0)),
}
BY_LANGUAGE = {"hi": {"fast": "S4X42p", "slow": "StW331pkc"}, "ta": {"fast": "Pj", "slow": "HtW331"}}


def choose(seconds_per_weight: float, lang: str) -> str:
    """The name of B's arrangement for a voice prompt of ``seconds_per_weight`` in ``lang`` ("hi" or "ta"): the fast arrangement
    below ``THRESHOLD``, else the slow one."""
    if lang not in BY_LANGUAGE:
        raise ValueError(f"no arrangement for language {lang!r} (hi, ta)")
    return BY_LANGUAGE[lang]["fast" if seconds_per_weight < THRESHOLD else "slow"]


def voice_type(seconds_per_weight: float) -> str:
    return "fast" if seconds_per_weight < THRESHOLD else "slow"
