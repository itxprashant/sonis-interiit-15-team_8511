"""Rule-based romaniser: Devanagari -> casual Latin with spelling variants (आपका -> aapka / apka, थे -> the / thay).

Training templates get many realistic spellings of each Hindi word, so a tagger learns language identity rather than a
list of spellings. Very common chat spellings come from ``data/roman_overrides.tsv``.
"""
from __future__ import annotations

import random
import unicodedata
from functools import lru_cache

from frontend.common.reading import tables

CONS = {'क': ['k'], 'ख': ['kh'], 'ग': ['g'], 'घ': ['gh'], 'ङ': ['n'], 'च': ['ch'], 'छ': ['chh', 'ch'], 'ज': ['j'],
        'झ': ['jh'], 'ञ': ['n'], 'ट': ['t'], 'ठ': ['th'], 'ड': ['d'], 'ढ': ['dh'], 'ण': ['n'], 'त': ['t'], 'थ': ['th'],
        'द': ['d'], 'ध': ['dh'], 'न': ['n'], 'प': ['p'], 'फ': ['ph', 'f'], 'ब': ['b'], 'भ': ['bh'], 'म': ['m'],
        'य': ['y'], 'र': ['r'], 'ल': ['l'], 'व': ['v', 'w'], 'श': ['sh'], 'ष': ['sh'], 'स': ['s'], 'ह': ['h']}
NUKTA = {'क': ['q', 'k'], 'ख': ['kh'], 'ग': ['g'], 'ज': ['z', 'j'], 'ड': ['d', 'r'], 'ढ': ['dh', 'rh'], 'फ': ['f']}
VOWELS = {'अ': ['a'], 'आ': ['aa', 'a'], 'इ': ['i'], 'ई': ['i', 'ee'], 'उ': ['u'], 'ऊ': ['u', 'oo'], 'ए': ['e'],
          'ऐ': ['ai', 'e'], 'ओ': ['o'], 'औ': ['au', 'ou'], 'ऋ': ['ri'], 'ऑ': ['o']}
MATRAS = {'ा': ['aa', 'a'], 'ि': ['i'], 'ी': ['i', 'ee'], 'ु': ['u'], 'ू': ['u', 'oo'], 'े': ['e'], 'ै': ['ai', 'e'],
          'ो': ['o'], 'ौ': ['au', 'ou'], 'ृ': ['ri'], 'ॉ': ['o']}
VIRAMA, NUK, ANUSVARA, CHANDRABINDU, VISARGA = '्', '़', 'ं', 'ँ', 'ः'


@lru_cache(maxsize=1)
def overrides() -> dict[str, list[str]]:
    """Devanagari word (NFC) -> chat spellings, most common first."""
    out = {}
    for w, v in tables.roman_overrides().items():
        out[w] = v
        out[unicodedata.normalize("NFC", w)] = v
    return out


def _units(word):
    """Split a Devanagari word into (roman options, vowel kind) units. kind: 'schwa' | 'vowel' | 'none' | 'indep'."""
    w = unicodedata.normalize("NFD", word)
    units, i = [], 0
    while i < len(w):
        ch = w[i]
        if ch in CONS:
            opts = CONS[ch]
            if i + 1 < len(w) and w[i + 1] == NUK:
                opts = NUKTA.get(ch, opts)
                i += 1
            vowel, kind = None, "schwa"
            if i + 1 < len(w) and w[i + 1] in MATRAS:
                vowel, kind = MATRAS[w[i + 1]], "vowel"
                i += 1
            elif i + 1 < len(w) and w[i + 1] == VIRAMA:
                kind = "none"
                i += 1
            units.append({"c": opts, "v": vowel, "kind": kind, "nasal": False})
        elif ch in VOWELS:
            units.append({"c": [""], "v": VOWELS[ch], "kind": "indep", "nasal": False})
        elif ch in (ANUSVARA, CHANDRABINDU) and units:
            units[-1]["nasal"] = True
        elif ch == VISARGA:
            units.append({"c": ["h"], "v": None, "kind": "none", "nasal": False})
        i += 1
    # schwa deletion, right to left: drop final schwa, and schwa in a V C _ C V context
    for j in range(len(units) - 1, -1, -1):
        u = units[j]
        if u["kind"] != "schwa":
            continue
        if j == len(units) - 1 and j > 0:
            u["kind"] = "none"
            continue
        if 0 < j < len(units) - 1:
            prev_has_v = units[j - 1]["kind"] in ("schwa", "vowel", "indep")
            nxt = units[j + 1]
            if prev_has_v and nxt["kind"] in ("schwa", "vowel") and nxt["c"] != [""]:
                u["kind"] = "none"
    return units


def romanise(word, rng=None):
    """One casual romanisation of a Devanagari word (random variant if rng is given, else the most common)."""
    pick = (lambda xs: xs[0]) if rng is None else (lambda xs: xs[0] if rng.random() < 0.6 else rng.choice(xs))
    key = unicodedata.normalize("NFC", word)
    if key in overrides():
        return pick(overrides()[key])
    out = []
    units = _units(word)
    for j, u in enumerate(units):
        s = pick(u["c"])
        last = j == len(units) - 1
        if u["kind"] in ("vowel", "indep"):
            opts = u["v"]
            if last and opts[0] == "aa":
                opts = ["a", "aa"]          # final aa is usually typed a: kiraya, sakta
            s += pick(opts)
        elif u["kind"] == "schwa":
            s += "a"
        nxt = units[j + 1] if j + 1 < len(units) else None
        # glide: a vowel followed by an independent e/ee is often typed with a y (aaye, liye, dijiye)
        if nxt is not None and nxt["kind"] == "indep" and u["kind"] in ("vowel", "indep", "schwa") \
                and nxt["v"][0] in ("e", "i") and (rng is None or rng.random() < 0.7):
            s += "y"
        if u["nasal"]:
            labial = nxt is not None and nxt["c"][0][:1] in ("p", "b", "m", "f")
            drop = last and rng is not None and rng.random() < 0.3
            if not drop:
                s += "m" if labial and (rng is None or rng.random() < 0.7) else "n"
        out.append(s)
    r = "".join(out)
    return r or word


def romanise_variants(word, n=12, seed=0):
    rng = random.Random(seed)
    vs = [romanise(word)] + [romanise(word, rng) for _ in range(n)]
    key = unicodedata.normalize("NFC", word)
    if key in overrides():
        vs = overrides()[key] + vs
    return list(dict.fromkeys(vs))
