"""JSONL with the repo's rule: ``ensure_ascii=False``, ``sort_keys=True`` (AGENTS.md "Rules").

    rows = jsonl.read(path)                 # list of dicts; blank lines skipped
    jsonl.write(path, rows)                 # one line per row, overwritten
    jsonl.append(path, row)                 # one line added
    jsonl.dumps(obj)                        # one line, no trailing newline
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def dumps(obj: Any, **kw) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, **kw)


def iter_rows(path) -> Iterator[Any]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip(): yield json.loads(line)


def read(path) -> list:
    return list(iter_rows(path))


def write(path, rows: Iterable[Any], **kw) -> int:
    """Write ``rows`` to ``path`` (parent folders made), return the row count; ``kw`` goes to ``json.dumps`` (``default=str``)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(dumps(r, **kw) + "\n"); n += 1
    return n


def append(path, row: Any, **kw) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(dumps(row, **kw) + "\n")
