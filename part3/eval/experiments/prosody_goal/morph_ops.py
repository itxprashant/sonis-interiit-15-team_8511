"""D7 morph operators: a thin wrapper over Member D's ``member_d/morph/morph.py`` (skip / insert / repeat / repeat2 / partial / stall) for ``bench_build``.

    from eval.experiments.prosody_goal import morph_ops as M
    res = M.apply("skip", wav, sr, words, clip_id)            # (wave, label, verbatim_text) | None (no eligible word)
    M.size("skip", label)                                     # the op's own size number, or None (exempt from rule 2)

Member D's file is NOT copied: it is loaded from ``$MORPH_PY`` (default ``third_party/member_d_morph/morph.py``; pull it read-only with
``scp user@login.example.org:/path/to/workdir/member_d/morph/morph.py third_party/member_d_morph/``).
Differences from ``bench_ops``: the sites and parameters inside an op are drawn from ``RandomState(crc32(clip_id|op))`` (its own rule, kept), the
word table needs ``{w, start, end}`` (bench words have ``word``), ``insert`` needs a donor word of the same system (``donor`` = a function
``(rng, sr) -> (segment, word) | None``; without one it returns None), and ``repeat2`` is Hindi function words only.
There is no dose: each op makes ONE edit of a random size, which is why D7 is a family without three levels (README: mapped to ordinal levels
by size, exempt from rule 2 when the op has no size).
"""
from __future__ import annotations

import importlib.util
import os
import zlib
from pathlib import Path

import numpy as np

OPS = ("repeat", "repeat2", "partial", "stall", "skip", "insert")
SIZE_KEY = {"repeat": "pause", "repeat2": "pause", "partial": "frac", "stall": "factor", "skip": "removed_s", "insert": None}
_MOD = None


def _morph():
    global _MOD
    if _MOD is None:
        path = Path(os.environ.get("MORPH_PY", Path(__file__).resolve().parents[3] / "third_party/member_d_morph/morph.py"))
        spec = importlib.util.spec_from_file_location("member_d_morph", path)
        _MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_MOD)
    return _MOD


def apply(op: str, wav, sr: int, words, clip_id: str, donor=None):
    """One morph edit. ``words``: bench words (``word, start, end``). -> (float32 wave, label dict, verbatim text) or None."""
    if op not in OPS:
        raise ValueError(f"unknown op {op!r}")
    m = _morph()
    table = [{"w": w["word"], "start": float(w["start"]), "end": float(w["end"])} for w in words]
    if len(table) < 3:
        return None
    clip = m.Clip(np.asarray(wav, dtype=np.float32), sr, table)
    rng = np.random.RandomState(zlib.crc32(f"{clip_id}|{op}".encode()))
    res = m.make(op, clip, rng, donor or (lambda rng_, sr_: None))
    if res is None:
        return None
    y, label, verbatim = res
    return np.clip(y, -1, 1).astype(np.float32), label, verbatim


def size(op: str, label: dict):
    k = SIZE_KEY[op]
    return None if k is None else float(label[k])
