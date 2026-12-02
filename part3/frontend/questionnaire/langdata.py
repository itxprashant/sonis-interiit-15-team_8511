"""Read and write the per-language data of a generated language as JSON, with Python's types kept.

``generated/<code>_core.json`` (the number-core tables ``T``) and ``generated/<code>_functions.json`` (``WORDS``, ``PARTS``, ``JOINS``,
``MARKS`` ...) hold the data; the ``.py`` files next to them only read it (``load(__file__)``). JSON has no tuples and no int keys, and
the tables use both (``MARKS`` values are pairs, ``PARTS`` maps an hour to a part of the day), so they are written as
``{"$t": [...]}`` and ``{"$m": [[key, value], ...]}``; ``load(dump(x)) == x`` with the same types and the same key order (dicts are
written sorted by key, as ``pprint`` wrote them).
"""
from __future__ import annotations

import json
from pathlib import Path


def _sorted_items(d: dict):
    try:
        return sorted(d.items(), key=lambda kv: kv[0])
    except TypeError:
        return sorted(d.items(), key=lambda kv: (type(kv[0]).__name__, str(kv[0])))


def encode(x):
    if isinstance(x, tuple):
        return {"$t": [encode(v) for v in x]}
    if isinstance(x, list):
        return [encode(v) for v in x]
    if isinstance(x, dict):
        items = _sorted_items(x)
        if all(isinstance(k, str) for k, _ in items):
            assert not any(k in ("$t", "$m") for k, _ in items), "a key clashes with the codec's markers"
            return {k: encode(v) for k, v in items}
        return {"$m": [[encode(k), encode(v)] for k, v in items]}
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    raise TypeError(f"cannot store {type(x).__name__} as language data")


def decode(x):
    if isinstance(x, list):
        return [decode(v) for v in x]
    if isinstance(x, dict):
        if set(x) == {"$t"}:
            return tuple(decode(v) for v in x["$t"])
        if set(x) == {"$m"}:
            return {decode(k): decode(v) for k, v in x["$m"]}
        return {k: decode(v) for k, v in x.items()}
    return x


def dumps(obj) -> str:
    """the text of the JSON file (one top-level entry per line group, non-ASCII kept)"""
    return json.dumps(encode(obj), ensure_ascii=False, indent=1) + "\n"


def loads(text: str):
    return decode(json.loads(text))


def path_for(module_file) -> Path:
    """``generated/ta_core.py`` -> ``generated/ta_core.json``"""
    return Path(module_file).with_suffix(".json")


def load(module_file):
    """the data next to a generated module: ``load(__file__)``"""
    return loads(path_for(module_file).read_text(encoding="utf-8"))
