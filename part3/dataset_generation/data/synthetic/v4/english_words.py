"""Word lists learned from the Gemma labels (no outside word list), per pair:
  en:     Latin words that must be written as [English] (Gemma: PLAIN + en in >= 95% of >= 20 uses)
  native: Latin words that must NOT be inside [...] (Gemma: hi or ta in >= 95% of >= 20 uses), e.g. khana, roz, aapka
Collision words (hi-en `to`, `main`, `the`, `me`, `do`; ta-en `po`, `da`) are mixed in the labels,
so they stay out automatically. Built once (~12 s) and cached under outputs/synth_v4/_cache/.
"""
from __future__ import annotations

import collections
import gzip
import json
import re
from pathlib import Path

from shared.paths import GEMMA_TRAIN, SYNTH_V4_RUNS

MIN_COUNT, MIN_EN = 20, 0.95
_WORD = re.compile(r"^[^A-Za-z]+|[^A-Za-z]+$")


def build(path: Path = GEMMA_TRAIN) -> dict[str, set[str]]:
    counts: dict[str, dict[str, collections.Counter]] = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] != "train" or r["source"].startswith("claude_synth"):
                continue
            for t, g, la in zip(r["tokens"], r["tags"], r["langs"]):
                w = _WORD.sub("", t).lower()
                if g == "PLAIN" and len(w) >= 2 and w.isascii() and w.isalpha():
                    counts[r["pair"]][w][la] += 1
    out = {}
    for pair, ws in counts.items():
        nat = "ta" if pair == "ta-en" else "hi"
        big = {w: c for w, c in ws.items() if sum(c.values()) >= MIN_COUNT}
        out[pair] = {w for w, c in big.items() if c["en"] / sum(c.values()) >= MIN_EN}
        out[pair + ":native"] = {w for w, c in big.items() if c[nat] / sum(c.values()) >= MIN_EN}
    return out


def load(path: Path = GEMMA_TRAIN) -> dict[str, set[str]]:
    st = path.stat()
    cache = SYNTH_V4_RUNS / "_cache" / f"word_lists_v2_{st.st_size}_{int(st.st_mtime)}.json"
    if cache.exists():
        return {k: set(v) for k, v in json.loads(cache.read_text(encoding="utf-8")).items()}
    sets = build(path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({k: sorted(v) for k, v in sets.items()}, ensure_ascii=False), encoding="utf-8")
    return sets


def outside_brackets(markup: str) -> list[str]:
    """Plain Latin words of a template (not in [...], slots, names or titles); a romanised suffix after a hyphen
    (`-la`, `-ku`) is its own word."""
    s = re.sub(r"\[[^\]]*\](-[A-Za-z]+)?|\{[^{}]*\}|<[^<>]*>|\^[^^]*\^", " ", markup)
    out = []
    for tok in s.split():
        for part in tok.split("-"):
            w = _WORD.sub("", part)
            if w and w.isascii() and w.isalpha():
                out.append(w)
    return out


def inside_brackets(markup: str) -> list[str]:
    """Latin words written inside [...]."""
    return [w for b in re.findall(r"\[([^\]]*)\]", markup) for t in b.split() for w in [_WORD.sub("", t)]
            if w and w.isascii() and w.isalpha()]
