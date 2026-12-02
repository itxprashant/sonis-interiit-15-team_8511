"""Acronym lexicon: is a capitals word spelled letter by letter (L -> tag LETTERS) or said as a word (W -> PLAIN)?
AMB = depends on context (also a common word, a pronoun, a roman numeral): never forced, never used in acronym slots.

Sources, later ones override earlier ones:
  1. Gemma labels on the real training rows (ALL-CAPS words seen >= 5 times, not Hindi/Tamil words typed in caps):
     >= 80% LETTERS -> L, <= 20% -> W.
  2. CMU Pronouncing Dictionary (third_party/cmudict/cmudict.dict, optional): a pronunciation equal to the letter
     names -> L; otherwise W unless Gemma said L (CMU only knows the English homograph of IT, OTT, LED ...).
  3. No vowel at all (HDFC, SBI, BJP) -> L.
  4. lexicon/acronyms_curated.tsv: hand-reviewed readings (Indian institutions, exams, parties, schemes, global
     acronyms) and the cases where Gemma is inconsistent or wrong (ISRO, AIIMS, UNESCO, NEET ...).
Built once and cached under outputs/synth_v4/_cache/.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import re
from pathlib import Path

from shared.paths import GEMMA_TRAIN, SYNTH_V4_RUNS, THIRD_PARTY

HERE = Path(__file__).resolve().parent
CURATED = HERE / "lexicon" / "acronyms_curated.tsv"
CMU = THIRD_PARTY / "cmudict" / "cmudict.dict"      # pip download cmudict; the .dict file from the wheel
LETTER_NAMES = {"A": "EY", "B": "B IY", "C": "S IY", "D": "D IY", "E": "IY", "F": "EH F", "G": "JH IY", "H": "EY CH",
                "I": "AY", "J": "JH EY", "K": "K EY", "L": "EH L", "M": "EH M", "N": "EH N", "O": "OW", "P": "P IY",
                "Q": "K Y UW", "R": "AA R", "S": "EH S", "T": "T IY", "U": "Y UW", "V": "V IY",
                "W": "D AH B AH L Y UW", "X": "EH K S", "Y": "W AY", "Z": "Z IY"}
_EDGE = re.compile(r"^[^A-Za-z]+|[^A-Za-z]+$")


def curated() -> dict[str, str]:
    out = {}
    for line in CURATED.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        word, reading = line.split("\t")[:2]
        assert reading in ("L", "W", "AMB"), line
        out[word.strip().upper()] = reading
    return out


def _cmu() -> dict[str, list[str]]:
    if not CMU.exists():
        return {}
    d: dict[str, list[str]] = {}
    for line in CMU.read_text(encoding="latin-1").splitlines():
        w, *ph = line.split()
        d.setdefault(re.sub(r"\(\d+\)$", "", w).upper(), []).append(re.sub(r"\d", "", " ".join(ph)))
    return d


def build(path: Path = GEMMA_TRAIN) -> tuple[dict[str, str], collections.Counter]:
    counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] != "train" or r["source"].startswith("claude_synth"):
                continue
            for t, g, la in zip(r["tokens"], r["tags"], r["langs"]):
                w = _EDGE.sub("", t)
                if 2 <= len(w) <= 8 and w.isascii() and w.isalpha() and w.isupper() and g in ("LETTERS", "PLAIN"):
                    counts[w][(g, la)] += 1
    cmu, lex, src = _cmu(), {}, collections.Counter()
    for w, c in counts.items():
        n = sum(c.values())
        native = sum(v for (g, la), v in c.items() if g == "PLAIN" and la in ("hi", "ta"))
        if n < 3 or native / n >= 0.5:                # rare, or a Hindi / Tamil word typed in capitals
            continue
        share = sum(v for (g, _), v in c.items() if g == "LETTERS") / n
        if share >= 0.8:
            lex[w] = "L"; src["gemma L"] += 1
        elif share <= 0.2:
            lex[w] = "W"; src["gemma W"] += 1
    for w in set(counts) | set():
        if w not in cmu or not re.search(r"[AEIOUY]", w):
            continue
        spelled = " ".join(LETTER_NAMES[ch] for ch in w)
        if any(p == spelled for p in cmu[w]):
            lex[w] = "L"; src["cmu L"] += 1
        elif lex.get(w) != "L":
            lex[w] = "W"; src["cmu W"] += 1
    for w, cw in counts.items():
        if w not in lex and len(w) >= 2 and not re.search(r"[AEIOUY]", w) and sum(cw.values()) >= 2:
            lex[w] = "L"; src["no vowel"] += 1
    for w, reading in curated().items():
        lex[w] = reading; src["curated"] += 1
    return lex, src


def load(path: Path = GEMMA_TRAIN) -> dict[str, str]:
    st = path.stat()
    key = hashlib.sha1(f"{st.st_size}{int(st.st_mtime)}{CURATED.read_bytes()}{CMU.exists()}".encode()).hexdigest()[:10]
    cache = SYNTH_V4_RUNS / "_cache" / f"acronyms_{key}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    lex, _ = build(path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(lex, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return lex


def build_pools(path: Path = GEMMA_TRAIN) -> dict[str, list[str]]:
    """Fill values for {ACRO_SPELLED} / {ACRO_WORD}: real acronyms only (not ordinary English words in capitals).
    spelled = curated L + Gemma-consistent L (>= 5 uses, >= 90% LETTERS); word = curated W + Gemma-consistent W
    that are not plain English / Hindi / Tamil words. 10% of each pool is held out (``*_heldout``) so evaluation
    can test acronyms the tagger never saw in training fills."""
    from .english_words import load as load_words
    words = load_words(path)
    common = {w.upper() for k, v in words.items() for w in v}          # ordinary words of either pair
    cur = curated()
    counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] != "train" or r["source"].startswith("claude_synth"):
                continue
            for t, g in zip(r["tokens"], r["tags"]):
                w = _EDGE.sub("", t)
                if 2 <= len(w) <= 7 and w.isascii() and w.isalpha() and w.isupper() and g in ("LETTERS", "PLAIN"):
                    counts[w][g] += 1
    pools = {"L": {w for w, r in cur.items() if r == "L"}, "W": {w for w, r in cur.items() if r == "W"}}
    for w, c in counts.items():
        n = sum(c.values())
        if n < 5 or w in cur or w in common:
            continue
        if c["LETTERS"] / n >= 0.9:
            pools["L"].add(w)
    out = {}
    for k, ws in pools.items():
        ws = sorted(ws)
        held = {w for w in ws if int(hashlib.sha1(w.encode()).hexdigest(), 16) % 10 == 0}
        out[k] = [w for w in ws if w not in held]
        out[k + "_heldout"] = sorted(held)
    return out


def pools() -> dict[str, list[str]]:
    st = GEMMA_TRAIN.stat()
    key = hashlib.sha1(f"{st.st_size}{int(st.st_mtime)}{CURATED.read_bytes()}".encode()).hexdigest()[:10]
    cache = SYNTH_V4_RUNS / "_cache" / f"acronym_pools_{key}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    p = build_pools()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")
    return p


CONSONANTS = "BCDFGHJKLMNPQRSTVWXZ"


def made_up_spelled(rng) -> str:
    """An invented vowel-less acronym (2-5 letters): always spelled, so the tagger learns the pattern, not the list."""
    return "".join(rng.choice(CONSONANTS) for _ in range(rng.choice([2, 3, 3, 4, 4, 5])))


def slot_value(kind: str, rng=None) -> str:
    """One fill value. kind: ACRO_SPELLED (80% real, 20% invented) or ACRO_WORD."""
    p = pools()
    if kind == "ACRO_SPELLED":
        if rng is not None and rng.random() < 0.2:
            return made_up_spelled(rng)
        pool = p["L"]
    else:
        pool = p["W"]
    return rng.choice(pool) if rng is not None else pool[0]
