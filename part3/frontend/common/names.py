"""Indian names table (``frontend/data/names.tsv``): romanised spellings with Devanagari and Tamil forms.

    native("Rahul Sharma", "hi")   -> "राहुल शर्मा" (unknown parts stay as written)
    forms("rahul sharma", "ta")    -> every Tamil spelling of the full name
    pools()                        -> the synthetic-data name pools, split train / test by a fixed seed

The table is a transliteration aid for NAME spans and the source of names in synthetic templates; it is not a tagger.
"""
from __future__ import annotations

import itertools
import random
import re
from functools import lru_cache

from frontend.common import scripts
from shared.paths import FRONTEND_DATA

TABLE = FRONTEND_DATA / "names.tsv"
POOL_SEEDS = {"hi_first": 1, "hi_last": 2, "ta_first": 3, "ta_last": 4}     # fixed: the pools define old data splits
_INDIC = re.compile(scripts.ANY)              # a letter of any registered Indian script


@lru_cache(maxsize=1)
def table() -> dict[str, tuple[list[str], list[str], list[str]]]:
    """key -> (romanised spellings, Devanagari forms, Tamil forms)"""
    out = {}
    for line in TABLE.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith(("#", "key\t")):
            continue
        key, latin, deva, tamil, _pools = (line.split("\t") + [""] * 5)[:5]
        split = lambda s: [x for x in s.split("|") if x]
        out[key] = (split(latin), split(deva), split(tamil))
    return out


@lru_cache(maxsize=1)
def by_latin() -> dict[str, str]:
    """lower-case romanised spelling -> key"""
    return {v.lower(): k for k, (lat, _, _) in table().items() for v in lat}


def forms(key: str, script: str) -> list[str]:
    """Every spelling of a (multi-word) name key in ``script`` ('latin', 'hi', 'ta'); a missing script falls back to
    Devanagari, then Latin."""
    # a language's column: English keeps the Latin spelling, a Devanagari language (Hindi, Bhojpuri) the Devanagari
    # one; a language the table has no column for keeps the name as written (Latin)
    idx = {"latin": 0, "en": 0, "hi": 1, "bho": 1, "ta": 2}.get(script, 0)
    parts = []
    for k in key.split():
        f = table()[k]
        parts.append(f[idx] or f[1] or f[0])
    return [" ".join(c) for c in itertools.product(*parts)]


def native(core: str, lang: str) -> str:
    """Native-script spelling of a name as written in the reply: known words from the table, native words unchanged,
    unknown Latin words kept as written. A table row with no spelling in the reply's script counts as unknown: ``forms``
    falls back to Devanagari, which a Tamil reply must not get (Ritu has no Tamil cell: it read रितु)."""
    code = scripts.WRITTEN_AS.get(lang, lang)
    out = []
    for w in core.split():
        if _INDIC.search(w):
            out.append(w)
            continue
        key = by_latin().get(w.lower())
        f = forms(key, lang) if key else []
        ok = f and (code not in scripts.SCRIPTS or scripts.is_native(f[0], code))
        out.append(f[0] if ok else w)
    return " ".join(out)


def _split_pool(keys, seed, frac_train=0.8):
    xs = sorted(set(keys))
    random.Random(seed).shuffle(xs)                 # the historical split; shared.rng would change the pools
    k = int(round(len(xs) * frac_train))  # noqa: RUF046 - the operand may be a numpy or Decimal value, so the int() is kept
    return {"train": xs[:k], "dev": xs[:k], "test": xs[k:]}


@lru_cache(maxsize=1)
def pools() -> dict[str, dict[str, list[str]]]:
    """pool (hi_first, hi_last, ta_first, ta_last) -> {train, dev, test} name keys"""
    members: dict[str, set] = {p: set() for p in POOL_SEEDS}
    for line in TABLE.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith(("#", "key\t")):
            continue
        key, *_rest = line.split("\t")
        pls = (line.split("\t") + [""] * 5)[4]
        for p in pls.split(","):
            if p:
                members[p].add(key)
    return {p: _split_pool(members[p], seed) for p, seed in POOL_SEEDS.items()}
