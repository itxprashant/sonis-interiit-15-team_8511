"""Functions the engine gives every rule expression, beside the language's numerals and its own ``functions`` modules.

Language-bound (``for_language``): table lookups in the reading language and calls back into the engine.

    month_name(mo)          weekday_name(wd)        currency_words(code) -> (major, minor)    scale_word(scale)
    unit_word(u, plural)    per_unit_word(u)        amount_unit_word(u)                       term(name): a Words field
    name_form(key)          read(spec): the whole reading of a nested value (readings.canonical)
    extended(spec): the spec carries a key of parse.EXTENDED_KEYS
    spell_code(s, groups), say_handle(s): codes and e-mail / UPI handles as English spells them

Parsing (``for_parsing``): ``month_number(word)``, ``english_month(word)``, ``parse(kind, text)``
(the whole parser on a part), ``parse_strict`` / ``parse_extended`` (only those stages), ``stage(kind, name, text)`` (a named
sub-chain of rules), ``number_value(text)`` (1,20,000 -> 120000; 2.50 -> 2.5), ``scale_multiplier(word)``, ``STOP``.

Text transforms a parse rule can ask for with ``on=`` (``transforms``), and the macros a ``match=`` pattern can use
(``expand_macros``): ``<<cue:KEY>>`` (every language's entries for a cue key, ``languages/cues.py``), ``<<range_sep>>``,
``<<num>>``, ``<<units>>``, ``<<per_units>>``, ``<<scale:number>>``, ``<<scale:amount>>``.
"""
from __future__ import annotations

import re

from frontend.common.reading import tables


def for_language(lang: str) -> dict:
    from frontend.common import names

    def read(spec):
        from frontend.common.reading.readings import canonical
        return canonical(spec, lang)

    def term(name):
        from frontend.common.reading.rulebook import rulebook
        return rulebook().languages[lang]["words"][name]

    def extended(spec):
        from frontend.common.reading.parse import EXTENDED_KEYS
        return any(k in spec for k in EXTENDED_KEYS)

    def spell_code(s, groups=None):
        from frontend.common.reading.tags import identifier
        return identifier.variants(s, groups)[0]

    def say_handle(s):
        from frontend.common.reading.tags import email
        return email.variants(s)[0]

    return {
        "month_name": lambda mo: tables.month_names()[lang][mo],
        "weekday_name": lambda wd: tables.weekdays()[0][wd][lang],
        "currency_words": lambda code: tables.currency_names(lang)[code],
        "scale_word": lambda sc: tables.scale_word(sc, lang),
        "unit_word": lambda u, plural=False: tables.unit_name(u, lang, plural),
        "per_unit_word": lambda u: tables.per_unit_name(u, lang),
        "amount_unit_word": lambda u: tables.amount_unit_name(u, lang),
        "name_form": lambda key: names.forms(key, lang)[0],
        "term": term, "read": read, "extended": extended, "spell_code": spell_code, "say_handle": say_handle,
    }


# ------------------------------------------------------------------------------------------------------------- parsing
def for_parsing() -> dict:
    def parse(kind, text):
        from frontend.common.reading.parse import parse_fact
        return parse_fact(kind, text)

    def parse_strict(kind, text):
        from frontend.common.reading import parse as P
        return P.parse_strict(kind, text)

    def parse_extended(kind, text):
        from frontend.common.reading import parse as P
        return P.parse_extended(kind, text)

    def stage(kind, name, text):
        from frontend.common.reading.rulebook import rulebook
        return rulebook().run_stage(kind, name, text)

    def number_value(text):
        v = float(text.replace(",", ""))
        return int(v) if v.is_integer() else v

    return {
        "month_number": lambda w: tables.month_surfaces()[0].get((w or "").lower()),
        "english_month": lambda w: tables.month_surfaces()[1].get((w or "").lower()),
        "scale_multiplier": lambda w: tables.scale_words()[1].get((w or "").lower()),
        "parse": parse, "parse_strict": parse_strict, "parse_extended": parse_extended, "stage": stage, "number_value": number_value,
    }


def transforms() -> dict:
    """``on=`` values of a parse rule: what the rule's regex is matched against."""
    from frontend.common.reading import parse as P
    from frontend.common.reading.tokens import ascii_digits

    return {
        "text": lambda t: t,                                   # as the stage received it
        "native": P.native_to_en,                              # native scale / currency / percent / clock words -> English
        "ascii": lambda t: ascii_digits(t).strip(),            # native digits -> ASCII
        "squashed": lambda t: re.sub(r"\s+", " ", t).strip(),  # runs of spaces -> one
        "fraction_slash": lambda t: t.replace("\u2044", "/"),    # the fraction slash ⁄ -> /
        "edge_punct": lambda t: t.strip(".,;"),                # trailing / leading . , ; dropped
    }


_MACRO = re.compile(r"<<([a-z_]+)(?::([a-z_:]+))?>>")


def expand_macros(pattern: str) -> str:
    """Replace the ``<<...>>`` macros of a match pattern with the regex they stand for (built from cues and tables)."""
    from frontend.common.reading import parse as P
    from frontend.common.reading.languages import cues
    from frontend.common.reading.tags import measure

    def rep(m):
        name, arg = m.group(1), m.group(2)
        if name == "cue":
            key, _, script = arg.partition(":")
            if script == "latin":            # <<cue:KEY:latin>>: only the entries written in Latin script
                return "|".join(w for w in cues.words(key) if w.isascii())
            return cues.alt(key)
        if name == "scale":
            return P.scale_regex(arg)
        return {"range_sep": P.RANGE_SEP, "num": P.NUM_P, "units": measure.unit_regex(),
                "per_units": measure.per_unit_regex()}[name]
    return _MACRO.sub(rep, pattern)                  # a function replacement is inserted literally
