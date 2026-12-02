"""The class set the tagger and the eval sets use: 14 span types (``TAGGER_CLASSES``) and 3 reading languages (``TAGGER_LANGS``).

Every span carries one type and every token one reading language. The types and their rules are in ``docs/components/tags.md``; the
runtime tagger's own label schema (parents, leaves, context subheads) is ``shared/tags_v7.py``. A class is added only when the
tagger must know it to pick a reading that the span attributes cannot express. Do not edit a label set in place.
"""

from __future__ import annotations

TAGGER_LANGS: tuple[str, ...] = ("en", "hi", "ta")

TAGGER_CLASSES: tuple[str, ...] = (
    "PLAIN",
    "CARDINAL",
    "ORDINAL",
    "FRACTION",
    "MONEY",
    "MEASURE",
    "DATETIME",
    "RANGE",
    "EMAIL",
    "PHONE",
    "ID",
    "LETTERS",
    "ABBREVIATION",
    "NAME",
)
