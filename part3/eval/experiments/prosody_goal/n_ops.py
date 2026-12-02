"""Text and plan operations of the next block's probes (README "Next block", Amendment N-1): N1 questions, N2 readings, N3 Tamil plan shape.

Every operation keeps the spoken digits and values; the arm differs from the base only as declared.

  statement_twin / question_text      N1: a question reply and the same words as a statement (final ``?`` written ``.``); ``Aqq`` writes the mark twice,
                                      ``Anoq`` leaves it off
  double_reading(h)                   N2: a spelled code's adjacent identical digit words read "double <digit>": the first word of each pair becomes ``double``
                                      (``zero zero`` -> ``double zero``), the second stays. Same word count, same digits in the same order, only code words change
  split_text / split_words            N2, Tamil: a long compound number word (15 characters or more) written as its component number words, separated by spaces
                                      (``இருபத்தைந்தாயிரம்`` -> ``இருபத்தைந்து ஆயிரம்``). Built from the frontend's own Tamil tables
                                      (``verbalisers.tamil``: ``thousands``, ``lt100``) so the split is the inverse of what the verbaliser composed, and ``ta_value`` reads
                                      the words back as a number to show the value is unchanged
  merge_short / major_plan            N3: Pj with phrases of fewer than 3 words merged into the next one; Pj cut only at sentence marks
"""
from __future__ import annotations

import dataclasses
import re
from functools import lru_cache

from frontend.handoff import Handoff, build
from frontend.handoff.plan import SPELLED
from frontend.handoff.sidecar import split_marks
from frontend.regex_based.verbalisers import tamil as TA

DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
SANDHI = ("க்", "ச்", "த்", "ப்")           # what ``tamil.join`` doubles onto a combining form (-த்து / -ற்று) before a word that starts with க ச த ப
SPLIT_MIN_CHARS = 15                         # "long compound number word"


# -------------------------------------------------------------------------------------------------------------- N1
def question_text(text: str, arm: str) -> str:
    """The A-arm text of a question reply under ``arm``: ``A`` as is, ``Aqq`` the final ``?`` written twice, ``Anoq`` the final ``?`` left off."""
    body = text.rstrip()
    if not body.endswith("?"):
        raise ValueError(f"not a question: {text[-30:]!r}")
    return {"A": body, "Aqq": body + "?", "Anoq": body[:-1]}[arm]


def is_question(text: str) -> bool:
    return text.rstrip().endswith("?")


def statement_twin(case: dict) -> dict:
    """The same reply as a statement: the source's final ``?`` written ``.``; labels, facts and every word unchanged. ``twin_of`` / ``control_of`` link it to
    its question; ``expected`` is the current renderer's text of the new reply."""
    raw = case["text"].rstrip()
    if not raw.endswith("?"):
        raise ValueError(f"{case['id']}: the reply does not end with ?")
    text = raw[:-1] + "."
    new = build(text, case["labels"], case["pair"], case.get("word_native")).text("current")
    return dict(case, id=f"{case['id']}~st", text=text, expected=new, final="statement", control_of=case["id"], twin_of=case["id"],
                note=(case.get("note") or "") + " statement twin: final ? written .")


# -------------------------------------------------------------------------------------------------------------- N2 codes
def doubled_digit_pairs(h: Handoff) -> list[int]:
    """Token indices ``i`` where tokens ``i`` and ``i+1`` are one digit word twice in a row inside one spelled-code group with no mark between
    (``zero zero``). A run of three gives one pair (the first two); the third word stays as it is."""
    out, i = [], 0
    while i < len(h.tokens) - 1:
        a, b = h.tokens[i], h.tokens[i + 1]
        if (a.core and b.core and a.group is not None and a.group == b.group and (a.typ or "").split(".")[0] in SPELLED
                and not a.trail and not b.lead and a.core.lower() in DIGIT_WORDS and a.core.lower() == b.core.lower()):
            out.append(i)
            i += 2
        else:
            i += 1
    return out


def double_reading(h: Handoff) -> Handoff:
    """``h`` with the first word of every doubled digit pair read ``double``. Same words in number and order, same groups, same boundaries."""
    tokens = list(h.tokens)
    for i in doubled_digit_pairs(h):
        t = tokens[i]
        tokens[i] = dataclasses.replace(t, text=t.lead + "double" + t.trail, core="double", changed=True)
    return dataclasses.replace(h, tokens=tokens)


def digits_of(words: list[str]) -> list[str]:
    """The digit string a list of spoken words says: ``double d`` is ``dd``, ``triple d`` ``ddd``; other words are skipped."""
    out, pending = [], 1
    for w in words:
        w = w.lower().strip(",.;:!?।")
        if w == "double":
            pending = 2
        elif w == "triple":
            pending = 3
        elif w in DIGIT_WORDS:
            out.append(str(DIGIT_WORDS.index(w)) * pending)
            pending = 1
    return list("".join(out))


DOUBLE_WORDS = frozenset(["double", "डबल", "डब्बल", "டபுள்", "டபிள்", "டபுல்", "டபல்"])


def expand_double(heard: str) -> str:
    """A transcript with every ``double <digit>`` (in English, Devanagari or Tamil letters) written as the digit twice, so a code spoken ``double two`` is read
    against the code's symbols as ``two two`` (``transcript.code_heard`` counts symbols; it has no word for ``double``)."""
    out, pending = [], False
    for tok in heard.split():
        if tok.strip(".,;:!?").lower() in DOUBLE_WORDS:
            pending = True
            continue
        out.append(tok)
        if pending:
            out.append(tok)
            pending = False
    return " ".join(out)


# -------------------------------------------------------------------------------------------------------------- N2 Tamil
@lru_cache(maxsize=1)
def split_table() -> dict[str, tuple[str, str]]:
    """{compound number word of 15 characters or more: (its two component words)}, composed with the verbaliser's own functions: the thousands part
    (N < 100, any sandhi ending ``த்``) = lt100(N) + ``ஆயிரம்`` / ``ஆயிரத்து``; a number 21-99 with a unit = tens word + unit word."""
    out = {}
    for t in range(2, 100):
        for combining, base in ((True, "ஆயிரத்து"), (False, "ஆயிரம்")):
            whole = TA.thousands(t, combining)
            for sfx in ("", *SANDHI):
                out[whole + sfx] = (TA.lt100(t), base + sfx)
    for t in range(2, 10):
        for u in range(1, 10):
            out[TA.lt100(10 * t + u)] = (TA.TENS[t], TA.ZERO_TO_19[u])
    return {w: parts for w, parts in out.items() if len(w) >= SPLIT_MIN_CHARS}


def split_words(words: list[str]) -> tuple[list[str], list[int]]:
    """(the words with every splittable long compound written as its two parts, the index in ``words`` each result word comes from)."""
    table, out, origin = split_table(), [], []
    for i, w in enumerate(words):
        for part in table.get(w, (w,)):
            out.append(part)
            origin.append(i)
    return out, origin


def split_text(text: str) -> tuple[str, dict[str, str]]:
    """``text`` with every splittable long compound word (marks around it kept) written as its parts; also {word: "part part"} of what was split."""
    table, done, pieces = split_table(), {}, []
    for tok in text.split(" "):
        lead, core, trail = split_marks(tok)
        if core in table:
            done[core] = " ".join(table[core])
            tok = lead + done[core] + trail
        pieces.append(tok)
    return " ".join(pieces), done


def long_compounds(words: list[str]) -> list[str]:
    table = split_table()
    return [w for w in words if w in table]


@lru_cache(maxsize=1)
def _value_atoms() -> dict[str, int]:
    atoms = {TA.ZERO_TO_19[n]: n for n in range(1, 20)}
    atoms.update({TA.lt100(n): n for n in range(1, 100)})
    atoms.update({TA.HUNDREDS[h]: 100 * h for h in range(1, 10)})
    atoms.update({TA.HUNDREDS_C[h]: 100 * h for h in range(1, 10)})
    atoms["ஒரு"] = 1
    for t in range(2, 100):
        for combining in (True, False):
            atoms[TA.thousands(t, combining)] = 1000 * t            # a fused thousands word is its own value
    return atoms


SCALES = {"ஆயிரம்": 1000, "ஆயிரத்து": 1000, "லட்சம்": 10 ** 5, "லட்சத்து": 10 ** 5, "கோடி": 10 ** 7, "கோடியே": 10 ** 7}


def ta_value(words: list[str]) -> int | None:
    """The integer a Tamil cardinal (as ``verbalisers.tamil.cardinal`` writes it, or with its compounds split) says; None when a word is not a number word.
    A sandhi consonant (``SANDHI``) written onto a word (``ஆயிரத்துத்``, ``நூற்றுப்``) is read as the word without it."""
    atoms, total, acc = _value_atoms(), 0, 0
    for w in words:
        if w.endswith(SANDHI) and w[:-2] in SCALES | atoms.keys():
            w = w[:-2]
        if w in SCALES:
            total += max(acc, 1) * SCALES[w]
            acc = 0
        elif w in atoms:
            acc += atoms[w]
        else:
            return None
    return total + acc


# -------------------------------------------------------------------------------------------------------------- N3
def merge_short(rows: list[dict], min_words: int = 3) -> list[dict]:
    """A phrase plan with every phrase of fewer than ``min_words`` words merged into the next phrase (a short last phrase into the one before it). The merged
    phrase keeps the later phrase's closing mark and silence; its text is the two texts joined by a space (cuts are never at glued endings)."""
    size = lambda r: r["words"][1] - r["words"][0] + 1

    def join(first, second):
        return dict(second, text=first["text"] + " " + second["text"], words=[first["words"][0], second["words"][1]])
    out, i = [dict(r) for r in rows], 0
    while i < len(out) - 1:
        if size(out[i]) < min_words:
            out[i:i + 2] = [join(out[i], out[i + 1])]
        else:
            i += 1
    if len(out) > 1 and size(out[-1]) < min_words:
        out[-2:] = [join(out[-2], out[-1])]
    return out


def phrase_spans(rows: list[dict] | None, n_words: int) -> list[tuple[int, int]]:
    """The word ranges a request speaks in one phrase each (the whole reply is one phrase when it has no plan)."""
    return [tuple(r["words"]) for r in rows] if rows else [(0, n_words - 1)]


def sentence_count(text: str) -> int:
    return len(re.findall(r"[.!?।…]", text))
