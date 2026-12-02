"""The reading library: parsers, readings, verbalisers, lookup tables and the Starlark rule book that say how a written fact is
read aloud. The span renderer (``frontend/renderer``) and the value scorer (``eval/scoring/p3.py``) build on it.

This was the shared half of the regex frontend (``frontend/regex_based``, discontinued 2026-11-29; its renderer, router and
markup tools are on branch ``docs/audit`` @ ``b88b2bc``, see ``docs/archive/README.md``).

    from frontend.common.reading.parse import parse_fact          # written fact -> value
    from frontend.common.reading.readings import canonical, accepted

Older tools (the value scorer, the synthetic-data scripts) take the library as ONE dict of names, ``namespace()`` /
``load_into(globals())``. Those names are assembled here from the modules; new code imports the modules directly.
"""
from __future__ import annotations

import collections
import copy
import gc
import hashlib
import itertools
import json
import math
import os
import random
import re
import time
import unicodedata

_cache: dict = {}


def _build() -> dict:
    from frontend.common import names
    from frontend.common.reading import (
        parse,
        readings,
        romaniser,
        spoken_text,
        tables,
        tokens,
    )
    from frontend.common.reading.verbalisers import english as EN
    from frontend.common.reading.verbalisers import hindi as HI
    from frontend.common.reading.verbalisers import tamil as TA

    months = tables.month_names()
    scales = tables.scale_readings()
    ns = {
        # modules the old layers imported into the namespace (the scorer script relies on them)
        "os": os, "re": re, "json": json, "math": math, "time": time, "random": random, "gc": gc, "unicodedata": unicodedata, "itertools": itertools,
        "collections": collections, "copy": copy, "hashlib": hashlib,
        # number words
        "HI_NUM": HI.NUM, "EN_ONES": EN.ONES, "EN_TENS": EN.TENS, "EN_ORD_ONES": EN.ORD_ONES,
        "HI_MONTH": months["hi"], "EN_MONTH": months["en"], "EN_MON_ABBR": months["en_abbr"], "TA_MONTH": months["ta"],
        "TA_DIGIT": TA.DIGIT, "TA_HOUR": TA.HOUR, "TA_ARAI": TA.HALF_HOUR, "TA_HOUR_ALT": TA.HOUR_ALT, "TA_ARAI_ALT": TA.HALF_HOUR_ALT,
        "HI_SCALE": {k: v[0] for k, v in scales.items()},
        "SCALE_VAL": {k: v[3] for k, v in scales.items()},
        "_TA_0_19": TA.ZERO_TO_19, "_TA_HUNDREDS": TA.HUNDREDS, "_TA_HUNDREDS_C": TA.HUNDREDS_C, "_TA_DOUBLE": TA.DOUBLE,
        "en_int": EN.cardinal, "hi_int": HI.cardinal, "en_ord": EN.ordinal, "en_year": EN.year, "hi_year": HI.year,
        "ta_lt100": TA.lt100, "ta_int": TA.cardinal, "ta_quantity": TA.quantity,
        "_hi_ord": HI.ordinal, "_ta_ord": TA.ordinal, "_ta_thousands": TA.thousands,
        # parsing and readings
        "parse_fact": parse.parse_fact, "canonical": readings.canonical, "accepted": readings.accepted,
        # tokens
        "pretokenize": tokens.pretokenize, "_split_punct": tokens.split_punct,
        "_cls": tokens.script_of, "detag": spoken_text.detag,
        # spoken-text helpers
        "TAG_RE": spoken_text.TAG_RE,
        "norm_words": spoken_text.norm_words, "norm": spoken_text.norm,
        "contains": spoken_text.contains,
        # names
        "NAMES": names.table(), "NAME_POOLS": names.pools(),
        # romaniser
        "romanise": romaniser.romanise,
    }
    return ns


def namespace() -> dict:
    """Process-wide cached dict of the library's names (do not mutate)."""
    if not _cache:
        _cache.update(_build())
    return _cache


def load_into(ns: dict) -> dict:
    """Put every library name into ``ns`` (``load_into(globals())`` in scripts). Returns ``ns``."""
    ns.update(namespace())
    return ns
