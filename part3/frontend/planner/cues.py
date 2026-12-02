"""Data the planner (frontend/planner/plan.py) reads outside the rule book.

The cue words themselves (what a bank statement, an address, a match report says; hours, minutes, endings) are lexicons of the
rule book: ``frontend/renderer/rules/<lang>/planner.star``, read through ``Engine.cue`` / ``Engine.phrase``. What stays here are
the two word tables that live in data files, because they are large and shared with other components:

    function_table()  the romanised function words of frontend/data/function_words.tsv (lower-cased)
    never_name()    words that are never a person's name: every frontend/data/<language>_function_words.tsv and every overlay file frontend/data/lang/<code>/function_words.tsv, one loader
"""
from __future__ import annotations

import csv
from functools import cache

from shared.paths import FRONTEND_DATA


def _first_column(path, lower=False) -> frozenset:
    with open(path, encoding="utf-8") as f:
        rows = csv.reader((l for l in f if not l.startswith("#")), delimiter="\t")
        next(rows, None)
        return frozenset((r[0].lower() if lower else r[0]) for r in rows if r)


@cache
def function_table() -> frozenset:
    return _first_column(FRONTEND_DATA / "function_words.tsv", lower=True)


@cache
def never_name() -> frozenset:
    """D16: function words of the languages that have a table of their own (``<language>_function_words.tsv``)"""
    from frontend.common.reading import tables
    out = frozenset()
    for path in sorted(FRONTEND_DATA.glob("*_function_words.tsv")) + tables.overlay_paths("function_words"):   # overlay: lang/<code>/function_words.tsv
        out |= _first_column(path)
    return out


def stem_in(word: str, lex) -> bool:
    """word (lower-cased core) is in lex, or is a native-script entry of lex with a glued case ending (the rule of ``Engine.cue(..., stem=True)``)"""
    if word in lex: return True
    if word and not word.isascii():
        return any(len(x) > 2 and not x.isascii() and word.startswith(x) for x in lex)
    return False


# the old module-level sets, as read-only views of the lexicons that replaced them (``cues.ADDRESS`` ...): for code outside the planner
_LEXICONS = {"ADDRESS": "cue_address", "BANK": "cue_bank", "MEDICAL": "cue_medical", "TRAIN": "cue_train", "RUN": "cue_run",
             "LEDGER": "cue_ledger", "MONEY_WORD": "cue_money_word", "DOC_NOUN": "cue_doc_noun", "INSTITUTION": "cue_institution",
             "STEPS": "cue_steps", "PRODUCT": "cue_product", "MEDICINE": "cue_medicine", "COUNT_NOUN": "cue_count_noun",
             "BRAND": "cue_brand", "MODEL_SUFFIX": "cue_model_suffix", "LABEL_WORDS": "cue_label_word", "DUR_UNIT_H": "duration_hour",
             "DUR_UNIT_M": "duration_minute", "NUMBER_WORDS": "cue_number_word", "MINIMUM_NOUN": "cue_minimum_noun",
             "DISTRICT_NOUN": "cue_district_noun", "ID_CUE": "cue_id", "HEAD_COUNT": "cue_head_count", "TOTAL_WORD": "cue_total",
             "TIME_CUE": "cue_time", "AFTER_NUMBER_UNIT": "cue_unit_after_number", "DURATION_CUE": "cue_duration"}


def __getattr__(name):
    if name in _LEXICONS:
        from frontend.renderer.engine import engine
        return frozenset(k.lower() for k in engine().lexicons[_LEXICONS[name]][0] if " " not in k)
    if name == "FUNCTION":
        return function_table() | __getattr__("FUNCTION_EXTRA")
    if name == "FUNCTION_EXTRA":
        from frontend.renderer.engine import engine
        return frozenset(k.lower() for k in engine().lexicons["cue_function_extra"][0])
    raise AttributeError(name)
