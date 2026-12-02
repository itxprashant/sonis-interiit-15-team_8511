"""Per-name RNGs so adding a source never reshuffles another."""

from __future__ import annotations

import hashlib
import random

SEED = 4                                                  # every seeded choice in the repo unless a caller says otherwise


def rng_for(*parts: str, seed: int = SEED) -> random.Random:
    material = "|".join((str(seed), "harvest", *parts)).encode("utf-8")
    n = int.from_bytes(hashlib.sha256(material).digest()[:16], "big")
    return random.Random(n)


def seeded_shuffle(rows: list[dict], rng: random.Random) -> list[dict]:
    ordered = sorted(rows, key=lambda r: r["id"])
    rng.shuffle(ordered)
    return ordered


def seeded_take(rows: list[dict], k: int | None, rng: random.Random) -> list[dict]:
    ordered = sorted(rows, key=lambda r: r["id"])
    if k is None or len(ordered) <= k:
        return ordered
    rng.shuffle(ordered)
    return sorted(ordered[:k], key=lambda r: r["id"])
