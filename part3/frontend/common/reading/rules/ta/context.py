"""Python resolvers for Tamil (declared in ``language.star`` with ``hook(...)``): changes that need the words around a fact: case endings on clock words and on the date noun, a written date noun or
clock word that the reading would otherwise say twice, two amounts the tagger merged, and sandhi on the rendered text.

Every hook here was called by the regex renderer (``route.py``, ``render.py``, removed 2026-11-29) at a fixed point; ``base.CONTEXT_HOOKS`` lists
them. Imports from the renderer are local to the functions: this module loads while the language registry is built.
"""
from __future__ import annotations

import re

from frontend.common.reading.verbalisers import tamil as TA

_TIME_WORD = re.compile(r"^(மணி)(.+)$")                  # மணிக்கு, மணிக்குள்ள, மணியில் ...
_NUMERIC_DATE = re.compile(r"\d{1,4}\s*[./-]\s*\d{1,2}(?:\s*[./-]\s*\d{2,4})?")
# Productive endings licensed here follow the explicit written noun; no word is removed merely because its surface resembles
# the end of a prior word.
_DAY_NOUN_ENDINGS = {"", "யில்", "யன்று", "யின்", "யை", "க்கு", "க்குள்", "யிலிருந்து", "யுடன்", "வரை"}


_SCALE_STEMS = ("கோடி", "லட்ச", "இலட்ச")               # a scale word, maybe with a glued case ending (கோடியாக)
_SCALE_BARE = {"கோடி", "லட்சம்", "இலட்சம்"}


def _core(tokens, idx):
    from frontend.common.reading.tokens import split_fact_punct
    return split_fact_punct(" ".join(tokens[i]["text"] for i in idx))[0]


def _parses(kind, core):
    from frontend.common.reading import parse as P
    try:
        return P.parse_fact(kind, core) is not None
    except Exception:          # a parser bug on odd input must not take the whole reply down  # noqa: BLE001 - any failure maps to the fallback value
        return False


# ------------------------------------------------------------------------------------------------------------ render
def fact_in_context(spec, text, written, tokens, toks):
    """A date written in digits is read the Tamil way (month, ordinal day, தேதி; year first before a written தேதியில); a
    clock time after a written மணி ("காலை மணி 9") does not say மணி again."""
    if spec.get("type") == "date":
        nx = toks[-1] + 1
        d, mo = spec.get("d"), spec.get("mo")
        if d and mo and not (spec.get("to_d") or spec.get("until") or spec.get("ord") or spec.get("wd")) \
                and _NUMERIC_DATE.fullmatch(written.strip()):
            from frontend.common.reading.rulebook import rulebook
            return rulebook().reader("ta", "date_numeric")(spec, nx < len(tokens) and tokens[nx]["text"].startswith("தேதி"))
    if spec.get("type") == "amount" and not spec.get("scale") and spec.get("cur") in (None, "INR") \
            and text.endswith(" ரூபாய்") and toks[-1] + 1 < len(tokens):
        nxt = tokens[toks[-1] + 1]["text"]
        if nxt.startswith(_SCALE_STEMS) and nxt not in _SCALE_BARE:
            # ரூ.27,067 கோடியிலிருந்து: the scale word keeps its written ending, so the rupee word goes first
            # (ரூபாய் இருபத்தேழாயிரத்து அறுபத்தேழு கோடியிலிருந்து), not between the number and its scale
            return "ரூபாய் " + text[:-len(" ரூபாய்")]
    if spec.get("type") == "time" and text.endswith(" மணி") and not spec.get("m") and \
            0 <= toks[0] - 1 < len(tokens) and tokens[toks[0] - 1]["text"].strip(".,") == "மணி":
        return text[:-len(" மணி")]
    return text


def tidy(s: str) -> str:
    """A case ending glued to a reading: நிமிடம் + க்கு -> நிமிடத்துக்கு, மணி + இல் -> மணியில்."""
    return TA.apply_sandhi(s)


# ------------------------------------------------------------------------------------------------------------- route
def split_amounts(tokens, idx, lo, hi):
    """A following scaled ரூ. amount owns its marker even if MuRIL merged two amounts."""
    from frontend.common.reading import parse as P
    if hi - lo < 2 or hi + 1 >= len(idx) or tokens[idx[hi - 1]]["text"] not in ("ரூ.", "ரூ"):
        return False
    if not re.match(r"\d", tokens[idx[hi]]["text"]):
        return False
    previous = _core(tokens, idx[lo:hi - 1])
    if not re.match(r"^(?:ரூ|₹|INR\b|Rs\b)", previous, re.IGNORECASE):
        return False
    # A suffix in "₹5 ரூ. 2026 ..." is not evidence for a second amount.
    # Both sides must parse independently, with explicit scale and no range or rate.
    for group in (previous, _core(tokens, idx[hi - 1:hi + 2])):
        try:
            spec = P.parse_fact("AMT", group)
        except (ValueError, ArithmeticError):
            return False
        if (not spec or spec.get("scale") not in ("lakh", "crore", "million", "billion")
                or "to" in spec or "per" in spec):
            return False
    return True


def after_time(tokens, idx, sub, kind, rlang, out_tok, out_lab):
    """'4:30 மணிக்கு' read as one TIME loses the case ending (reading ends in மணி): glue it back on."""
    from frontend.common.reading import parse as P
    from frontend.common.reading.tokens import split_punct
    if kind != "TIME":
        return
    last = sub[-1]
    m = _TIME_WORD.match(split_punct(tokens[last]["text"])[1] or "")
    if not m or len(sub) < 2:
        return
    if rlang != "ta":                                # English reading: "four thirty" + the Tamil word as written
        if _parses("TIME", _core(tokens, sub[:-1])):
            out_lab[last] = "TA"
        return
    rest = _core(tokens, sub[:-1])
    if not _parses("TIME", rest):              # "3 மணிக்கு": the bare number is not a time -> number + word
        if _parses("NUM", rest):
            for k, i in enumerate(sub[:-1]):
                out_lab[i] = f"{'B' if k == 0 else 'I'}-NUM.ta"
            out_lab[last] = "TA"
        return
    spec = P.parse_fact("TIME", rest)
    _lead, _body, p = split_punct(tokens[last]["text"])
    if "to_h" not in spec:                           # reading ends in மணி / நிமிடம்: glue the ending on (மணிக்கு,
        out_tok[last] = dict(tokens[last], text=m.group(2) + p, attached=True)   # நிமிடம்+க்கு -> நிமிடத்துக்கு in tidy)
        out_lab[last] = "TA"


def after_routing(tokens, labels):
    """Attach a written தேதி (with optional case) to the last actual ordinal date."""
    from frontend.common.reading import parse as P
    from frontend.common.reading.tokens import split_punct
    for i in range(1, len(tokens)):
        if labels[i] != "TA" or labels[i - 1] not in ("B-DATE.ta", "I-DATE.ta"):
            continue
        lead, word, punctuation = split_punct(tokens[i]["text"])
        if lead or not word.startswith("தேதி") or split_punct(tokens[i - 1]["text"])[2]:
            continue
        suffix = word[len("தேதி"):]
        if suffix not in _DAY_NOUN_ENDINGS:
            continue
        first = i - 1
        while first > 0 and labels[first] == "I-DATE.ta" and labels[first - 1] in ("B-DATE.ta", "I-DATE.ta"):
            first -= 1
        core = _core(tokens, list(range(first, i)))
        if "தேதி" in core:  # The source already wrote it once inside this item; a second noun must survive.
            continue
        spec = P.parse_fact("DATE", core)
        if not (spec and spec.get("ord") and spec.get("d") and not spec.get("y")
                and P.parse_fact("DATE", core + " தேதி") == spec):
            continue
        if suffix:
            # The canonical date supplied the noun; join only the written case ending. This mirrors the native clock-suffix
            # representation.
            tokens[i] = dict(tokens[i], text=suffix + punctuation, attached=True)
        else:
            labels[i] = "I-DATE.ta"
            if tokens[i].get("attached"):
                tokens[i] = dict(tokens[i], attached=False)
