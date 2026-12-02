"""Shared constants and loaders of the end-term listening rehearsal (PS 4.6, docs/reference/ps.md)."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

FACTS = "facts_and_names"             # Appendix A bootstrap keys
MIXED = "mixed_language_reading"
SYSTEMS = ("ours", "baseline")
POINTS = {FACTS: 3, MIXED: 2}          # PS: points = k x measure
VERDICTS = ("correct", "correct_unlisted", "wrong")
CORRECT = ("correct", "correct_unlisted")
# PS 4.6, word for word (a test checks them against docs/reference/ps.md)
QUESTIONS = (
    ("q1", "Right language", ("was every word said with the sounds of its own language? Answer no if a word is read in the wrong "
     "language (the Hindi *the* read as English “the”). Also answer no if an English word does not sound the way an Indian "
     "English speaker says it.")),
    ("q2", "Same person", ("did the voice stay the same person across every change of language? Answer no if, at any change, "
     "the voice sounds like a different speaker or its quality jumps.")),
    ("q3", "Natural", ("does it sound like a fluent bilingual speaker? Answer no for unnatural pauses at changes of language, "
     "stress in the wrong place, or a flat, robotic reading.")),
)
QUOTES = (   # the PS sentences the instructions block quotes
    "They hear each version once, blind and mixed together.",
    ("For each amount, date, time and ID, the listener writes down the words that they heard, in any script. The listener does "
    "not change the words to digits or symbols."),
    "For each name, the listener plays the reference recording of the name and answers if the reply said the name the same way.",
    "For each reply, a listener answers three yes-or-no questions. The listener passes the reply only if all three answers are yes.",
)


def sha(*parts, n=8) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:n]


def blind_code(seed: int, pooled_id: str, system: str) -> str:
    """Opaque clip id (also the audio file name); the key maps it back."""
    return sha(seed, "blind", pooled_id, system)


def item_id(pooled_id: str) -> str:
    """`team/item` -> `item`: the id the answer rows use."""
    return pooled_id.rsplit("/", 1)[-1]


def row_of(table: dict, pooled_id: str):
    """the reply / answer row of a pooled reply: keyed by its pooled id, else by its item id"""
    return table[pooled_id] if pooled_id in table else table[item_id(pooled_id)]


def check_item_ids(pooled_ids, table: dict) -> None:
    """rows keyed by item id only: two teams' replies with one item id would share a row (and its facts)"""
    seen = {}
    for p in sorted(pooled_ids):
        if p in table:
            continue
        i = item_id(p)
        if i in seen:
            raise ValueError(f"{seen[i]} and {p} share the item id {i!r}: key the reply and answer rows by pooled id")
        seen[i] = p


def js(x) -> str:
    """JSON safe inside <script>."""
    return json.dumps(x, ensure_ascii=False, sort_keys=True).replace("</", "<\\/")


def dump(path, x) -> None:
    Path(path).write_text(json.dumps(x, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")


def read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def read_manifest(path) -> list[dict]:
    """The generate command's manifest.csv; only system, pair, pooled_id, wav are read (wav made absolute)."""
    path = Path(path)
    with path.open(encoding="utf-8", newline="") as f:
        rows = [{k: r[k] for k in ("system", "pair", "pooled_id", "wav")} for r in csv.DictReader(f)]
    for r in rows:
        if r["system"] not in SYSTEMS:
            raise ValueError(f"unknown system {r['system']!r} in the manifest")
        r["wav"] = path.parent / r["wav"]
        if not r["wav"].is_file():
            raise FileNotFoundError(r["wav"])
    return rows


def load_answers(answers_dir, pair: str) -> dict[str, dict]:
    """item id -> answer row (`facts`, `names`) of one pair."""
    return {r["id"]: r for r in read_jsonl(Path(answers_dir) / f"{pair}.jsonl")}


def load_replies(replies_dir, pair: str) -> dict[str, str]:
    return {r["id"]: r["text"] for r in read_jsonl(Path(replies_dir) / f"{pair}.jsonl")}
