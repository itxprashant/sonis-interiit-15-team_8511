"""L1 length model (README "L1 length model"): the seconds to ask the generator for, for one phrase, as ``generate(duration=...)``.

    sufficient, natural, chosen = seconds_for(phrase_text, classes, voice_prompt_rate, prompt_artic_rate, lang, model)

    sufficient   the smallest length with P(all facts in the phrase heard) >= 0.95 under the logistic of ``l1_fit.py`` (frames per unit of text
                 weight, content class, the prompt's seconds per unit weight, language); 0 when the fit was not usable
    natural      native seconds of the phrase at the prompt's own articulation rate, pauses excluded (``l1_fit.py``: syllables, script mix,
                 end mark), plus the ``EDGE_S`` the generator spends on a phrase's own edges (as the study's floor does)
    chosen       max(sufficient, natural)

``model`` is the ``model.json`` ``l1_fit.py`` wrote (``load``). ``voice_prompt_rate`` = seconds per unit of text weight of the voice prompt
(``ref_frames / frame_rate / text_weight(ref_text)``, ``bind.json`` ``seconds_per_weight``); ``prompt_artic_rate`` = the prompt's articulation
rate in syllables per second (the study's ``voice_rates`` over its calibration clips). ``classes``: any of MONEY, DATETIME, ID (PHONE counts as ID,
RANGE as MONEY), empty for plain.

The study's job calls ``job_seconds`` for a phrase row that carries ``l1`` (``{"classes": [...], "lang": "hi"}``); the model is read from the
file named by ``L1_MODEL``.
"""
from __future__ import annotations

import functools
import json
import math
import os
import re
from pathlib import Path

from frontend.handoff import backend as B

EDGE_S = 0.2                        # = frontend.handoff.delivery.EDGE_S: the frames a generated phrase spends on its own edges
P_TARGET = 0.95
FRAME_RATE = 25.0
CLASSES = ("MONEY", "DATETIME", "ID")
ALIAS = {"PHONE": "ID", "RANGE": "MONEY", "NUM": "MONEY", "PCT": "MONEY", "AMT": "MONEY", "DATE": "DATETIME", "TIME": "DATETIME"}
MINOR, MAJOR = set(",;:"), set(".!?।॥")
MARKS = ",;:.!?।॥\"'“”‘’()[]{}…-–—"
INDIC = re.compile("[ऀ-ॿ஀-௿]")
NATURAL_FEATURES = ("const", "syl_native", "syl_latin", "words", "end_minor", "end_major")


def normalise_classes(classes) -> tuple[str, ...]:
    out = set()
    for c in classes or ():
        c = ALIAS.get(str(c).split(".")[0].upper(), str(c).split(".")[0].upper())
        if c in CLASSES:
            out.add(c)
    return tuple(sorted(out))


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def phrase_features(text: str) -> dict:
    """Natural-length features of the phrase as written: syllables of native-script and Latin-script words, words, and the mark it ends on."""
    native = latin = 0
    words = text.split()
    for w in words:
        w = w.strip(MARKS)
        n = B.syllables(w)
        if INDIC.search(w) or not re.search("[A-Za-z]", w):
            native += n
        else:
            latin += n
    last = text.rstrip()[-1:] if text.strip() else ""
    return {"const": 1.0, "syl_native": float(native), "syl_latin": float(latin), "words": float(len(words)),
                "end_minor": float(last in MINOR), "end_major": float(last in MAJOR)}


# --------------------------------------------------------------------------------------------------------------- the two parts
def natural_seconds(model: dict, text: str, lang: str, artic_rate: float) -> float:
    """Native speech seconds of the phrase at ``artic_rate`` (syllables/s, pauses out) + the edges."""
    coef = model["natural"][lang]["coef"]
    f = phrase_features(text)
    equivalent = max(sum(coef.get(k, 0.0) * f[k] for k in NATURAL_FEATURES), 0.5 * f["syl_native"] + 0.5 * f["syl_latin"], 0.5)   # syllables at the speaker's rate
    return equivalent / max(artic_rate, 1e-6) + EDGE_S


def sufficient_seconds(model: dict, text: str, classes, prompt_spw: float, lang: str, p: float = P_TARGET) -> float:
    """Smallest seconds with P(all facts heard) >= ``p``; the frames per unit weight are kept inside what the fit saw."""
    s = model.get("sufficient") or {}
    if not s.get("usable"):
        return 0.0
    c = s["coef"]
    weight = B.text_weight(text)
    base = c["const"] + c["log_prompt_spw"] * (math.log(prompt_spw) - s["center"]["log_prompt_spw"]) + c.get(lang, 0.0)
    base += sum(c.get(k, 0.0) for k in normalise_classes(classes))
    x = (logit(p) - base) / c["log_spw"] + s["center"]["log_spw"]
    lo, hi = s["support"]["log_spw"]
    return weight * math.exp(min(max(x, lo), hi))


def seconds_for(phrase_text: str, classes, voice_prompt_rate: float, prompt_artic_rate: float, lang: str, model: dict) -> tuple[float, float, float]:
    """(sufficient, natural, chosen) seconds for one phrase."""
    sufficient = sufficient_seconds(model, phrase_text, classes, voice_prompt_rate, lang)
    natural = natural_seconds(model, phrase_text, lang, prompt_artic_rate)
    return sufficient, natural, max(sufficient, natural)


# ---------------------------------------------------------------------------------------------------------------- the job's hook
@functools.cache
def load(path: str | None = None) -> dict:
    path = path or os.environ.get("L1_MODEL")
    if not path:
        raise FileNotFoundError("L1_MODEL=<model.json of l1_fit.py> is required for a phrase row with l1")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def job_seconds(model, prompt, segment: dict, frame_rate: float, voice_rate: float | None) -> float:
    """What ``job.phrase_seconds`` returns for a row with ``l1``: the chosen seconds, under this prompt and this voice's own rate."""
    if not voice_rate:
        raise ValueError("an L1 phrase needs the voice's own articulation rate (calibration clips of the table)")
    spw = int(prompt.ref_audio_tokens.size(-1)) / frame_rate / B.text_weight(prompt.ref_text)
    info = segment["l1"]
    _, _, chosen = seconds_for(segment["text"], info.get("classes"), spw, voice_rate, info["lang"], load())
    return max(chosen, 2.0 / frame_rate)


def row_with_l1(row: dict, classes, lang: str) -> dict:
    """A plan row with its fixed floor and ceiling removed and the L1 source set: the only change an L arm makes to a phrase."""
    out = {k: v for k, v in row.items() if k not in ("min_seconds", "max_seconds", "max_rate", "syllables")}
    out["l1"] = {"classes": list(normalise_classes(classes)), "lang": lang}
    return out
