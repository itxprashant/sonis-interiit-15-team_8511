"""The study's name rule, promoted on 2 Dec to ``frontend/common/name_reader.py`` (the default name path, ``RIME_NAMES=reader``)
and re-exported here so the study's scripts run as they did. Study-only below: the shipped path of 1 Dec with a swappable table
(``make_current_translit``) and the names table without the eval pools (``table_without_eval_pool``). Since the promotion LiveXlit
also adds the run, stem and English-ending keys itself: rerun a study arm with ``RIME_NAMES=table`` to get the 1 Dec LiveXlit.
"""
from __future__ import annotations

from collections.abc import Callable

from frontend.common import names, scripts
from frontend.common.name_reader import (  # noqa: F401  (the study's names)
    _NATIVE,
    LETTER_NAMES,
    POSITIONAL,
    STEPS,
    TLD,
    add_s,
    english_ending,
    lex_key,
    lex_word,
    make_rule_translit,
    phrase_readings,
    read_piece,
    read_word,
    run_readings,
    spells_letters,
)


def make_current_translit(tl, table=names.native) -> Callable[[str, str], str]:
    """pipeline.make_name_translit with a swappable table (the eval-pool-off setting)."""
    def name_translit(core: str, lang: str) -> str:
        out = []
        for part in core.split():
            known = table(part, lang)
            out.append(known if known != part or _NATIVE.search(part) else tl.name(part, lang))
        return " ".join(out)
    return name_translit


def table_without_eval_pool() -> Callable[[str, str], str]:
    """names.native over the table minus every key of an eval (``test``) pool: eval and dev-R names are drawn from those."""
    held = {k for pool in names.pools().values() for k in pool["test"]}
    by_latin = {v.lower(): k for k, (lat, _, _) in names.table().items() if k not in held for v in lat}
    code = lambda lang: scripts.WRITTEN_AS.get(lang, lang)

    def native(core: str, lang: str) -> str:                   # names.native's script check: no Devanagari in a Tamil reply
        out = []
        for w in core.split():
            if _NATIVE.search(w):
                out.append(w)
                continue
            key = by_latin.get(w.lower())
            f = names.forms(key, lang) if key else []
            ok = f and (code(lang) not in scripts.SCRIPTS or scripts.is_native(f[0], code(lang)))
            out.append(f[0] if ok else w)
        return " ".join(out)
    return native
