"""Python resolver for Hindi (declared in ``language.star`` with ``hook(...)``): changes that need the words around a fact: an ordinal agrees with its noun in gender and case.

An ordinal agrees with its noun: चौथी EMI, ग्यारहवीं बार, आपकी पाँचवीं किस्त; before a masculine noun that a postposition
follows it is oblique: दसवें floor से. The default stays the masculine direct form (पाँचवां). Cues, strongest first: the
written suffix (वीं / वें), the possessive just before (आपकी / आपके), the noun after (a short list of near-certain feminine
nouns), the postposition after the noun.
"""
from __future__ import annotations

import re

from frontend.common.reading.verbalisers import hindi as HI

_FEM_NOUNS = {"बार", "baar", "bar", "किस्त", "kist", "kisht", "emi", "e m i", "instalment", "installment", "service", "सर्विस",
              "visit", "विज़िट", "dose", "class", "क्लास", "कक्षा", "तारीख", "tareekh", "tarikh", "मंज़िल", "manzil", "वारी", "बारी"}
_FEM_POSS = {"आपकी", "हमारी", "मेरी", "तुम्हारी", "उनकी", "इसकी", "तेरी", "अपनी", "aapki", "hamari", "meri"}
_OBL_POSS = {"आपके", "हमारे", "मेरे", "तुम्हारे", "उनके", "इसके", "तेरे", "अपने", "aapke", "hamare", "mere"}
_POSTP = {"से", "पे", "पर", "में", "को", "तक", "के", "का", "की", "ने", "में।", "se", "pe", "par", "mein", "me", "ko", "tak", "ke", "ka"}
_COPULA = {"है", "हैं", "था", "थी", "थे", "हो", "होगा", "होगी", "hai", "hain", "tha", "thi"}
_FEM_FORMS = {"पहला": "पहली", "दूसरा": "दूसरी", "तीसरा": "तीसरी", "चौथा": "चौथी", "छठा": "छठी"}


def _bare(w: str) -> str:
    return re.sub(r"^[\W_]+|[\W_]+$", "", w or "").lower()


def hindi_agree(word: str, written: str, prev: str, nxt: str, nxt2: str, attr: str | None = None) -> str:
    """``word`` (the masculine direct ordinal) agreed with its context; ``written`` is the raw ordinal ("11वीं"), ``prev`` /
    ``nxt`` / ``nxt2`` the neighbouring words as written (empty when none). ``attr`` = the tagger v6 subclass context:
    "fem" makes it feminine unless the writer wrote a masculine 5वां (eval references disagree there, 12:45); None / "default" keep the rule."""
    if written.endswith(("वां", "वाँ", "वा")):  # the writer's own masculine direct form stands
        return word
    fem = attr == "fem" or written.endswith("वीं") or _bare(prev) in _FEM_POSS or _bare(nxt) in _FEM_NOUNS
    if fem and not written.endswith(("वें", "वे")):
        return _FEM_FORMS.get(word) or (word[:-2] + "ीं" if word.endswith("वां") else word)
    obl = written.endswith(("वें", "वे")) or _bare(prev) in _OBL_POSS or (
        nxt and _bare(nxt) not in _COPULA and _bare(nxt2) in _POSTP and not written.endswith(("वां", "वाँ", "वा")))
    if obl and word != "पहला" and word.endswith(("ा", "वां")):
        return HI.ordinal_oblique_word(word)
    return word


def fact_in_context(spec, text, written, tokens, toks):
    """A single ordinal number (not a range or a rate) agrees with the words around it."""
    if spec.get("ord") and spec.get("type") == "num" and "to" not in spec and "per" not in spec:
        w = lambda k: tokens[k]["text"] if 0 <= k < len(tokens) else ""
        return hindi_agree(text, written, w(toks[0] - 1), w(toks[-1] + 1), w(toks[-1] + 2), tokens[toks[0]].get("attr"))
    return text
