"""Meaning-preserving format perturbations of an eval reply (the fuzz of §1.1).

Each perturbation changes how a reply is written, never what it says: a person reading either version aloud says the
same words. ``PERTURBATIONS`` maps a name to ``fn(text, row, rng) -> text``; ``row`` is the eval row (facts, names, pair).
A perturbation that finds nothing to change returns the text unchanged (the harness reports it as not applicable).

The first eleven are the 24 Nov fuzz's list (directions doc §1.1); the rest add what chat models write (paragraph
breaks, partial shouting, inline code, en dashes in ranges, decomposed Unicode) and one realistic mix (``chatbot``).
"""
from __future__ import annotations

import re
import unicodedata

_SENT = re.compile(r"(?<=[.!?।])\s+")
_EMOJI_POOL = ["😊", "🙏", "✅", "📅", "💰", "👍🏽", "❤️", "📞", "🚚", "⚠️", "👨‍💻", "✨", "📌"]


_ABBR_END = re.compile(r"(?:^|\s)(?:[A-Za-z]|rs|re|dr|mr|mrs|ms|no|nos|smt|shri|st|vs|e\.g|i\.e|p\.a|w\.e\.f|mfg|exp|er|mohd|prof|sr|"
                       r"jr|lt|col|a/c|a\.m|p\.m|approx|govt|dept|ltd|pvt|co|ft|kg|km|sq|no)\.$", re.IGNORECASE)


def _sentences(text):
    """sentence split that does not cut after an abbreviation (Rs. 10,000 / Dr. Mehta) or before a digit or a lowercase"""
    parts = [s for s in _SENT.split(text.strip()) if s]
    out = []
    for p in parts:
        if out and (_ABBR_END.search(out[-1]) or re.match(r"[\d(a-z]", p)):
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out


def _spans(text, row, classes=None, names=True):
    """character spans of the gold facts (and names) in the text, non-overlapping, left to right"""
    want = [f["surface"] for f in row["facts"] if classes is None or f["cls"] in classes]
    if names:
        want += [n["surface"] for n in row.get("names", [])]
    spans = []
    for s in want:
        for m in re.finditer(re.escape(s), text):                   # whole words only: a name inside an e-mail is not one
            a, b = m.span()
            if s.strip() and (a == 0 or not text[a - 1].isalnum()) and (b == len(text) or not text[b].isalnum()):
                spans.append((a, b))
                break
    spans.sort()
    out = []
    for a, b in spans:
        if out and a < out[-1][1]:
            continue
        out.append((a, b))
    return out


def _wrap(text, spans, left, right=None):
    right = left if right is None else right
    for a, b in reversed(spans):
        text = text[:a] + left + text[a:b] + right + text[b:]
    return text


def bold_facts(text, row, rng):
    return _wrap(text, _spans(text, row), "**")


def allcaps(text, row, rng):
    return text.upper()


def zero_width(text, row, rng):
    words = text.split(" ")
    out = []
    for w in words:
        if len(w) >= 3 and rng.random() < 0.3:
            k = rng.randrange(1, len(w))
            w = w[:k] + "\u200b" + w[k:]
        out.append(w)
    return " ".join(out)


def fullwidth_digits(text, row, rng):
    return re.sub(r"[0-9]", lambda m: chr(ord(m.group(0)) + 0xFEE0), text)


def native_digits(text, row, rng):
    base = 0x0966 if row["pair"] == "hi-en" else 0x0BE6
    return re.sub(r"[0-9]", lambda m: chr(base + int(m.group(0))), text)


def no_space_punct(text, row, rng):
    return re.sub(r"([,.?!:;।])\s+(?=\S)", r"\1", text)


def bullets(text, row, rng):
    sents = _sentences(text)
    if len(sents) < 2:
        return text
    mark = rng.choice(["- ", "• ", "* "])
    return "\n".join(mark + s for s in sents)


def smart_quotes(text, row, rng):
    t = re.sub(r"(?<=\w)'(?=\w)", "’", text)
    t = re.sub(r"'([^']*)'", "‘\\1’", t)
    t = re.sub(r'"([^"]*)"', "“\\1”", t)
    return t


def nbsp(text, row, rng):
    return "".join(" " if c == " " and rng.random() < 0.5 else c for c in text)


def crlf(text, row, rng):
    sents = _sentences(text)
    return "\r\n".join(sents) if len(sents) >= 2 else text


def emoji(text, row, rng):
    sents = _sentences(text)
    out = []
    for i, s in enumerate(sents):
        if i == 0 and rng.random() < 0.5:
            s = rng.choice(_EMOJI_POOL) + " " + s
        s = s + " " + rng.choice(_EMOJI_POOL)
        out.append(s)
    return " ".join(out)


def newlines(text, row, rng):
    sents = _sentences(text)
    if len(sents) < 2:
        return text
    return "\n\n".join(re.sub(r"[.।]$", "", s) for s in sents)


def caps_run(text, row, rng):
    sents = _sentences(text)
    cands = [i for i, s in enumerate(sents) if len(re.findall(r"[A-Za-z]{2,}", s)) >= 3]
    if not cands:
        return text
    i = rng.choice(cands)
    sents[i] = sents[i].upper()
    return " ".join(sents)


def backticks(text, row, rng):
    return _wrap(text, _spans(text, row, classes={"ID", "PHONE", "EMAIL", "URL"}, names=False), "`")


def en_dash(text, row, rng):
    return re.sub(r"(?<=\d)-(?=\d)", "–", text)


def nfd(text, row, rng):
    return unicodedata.normalize("NFD", text)


def chatbot(text, row, rng):
    """what a chat model writes by default: facts in bold, one line per sentence as bullets, emoji"""
    t = bold_facts(text, row, rng)
    sents = _sentences(t)
    if len(sents) >= 2:
        t = "\n".join("- " + s for s in sents)
    return t + " " + rng.choice(_EMOJI_POOL)


def repeat_punct(text, row, rng):
    """chat emphasis: '!' -> '!!!', '?' -> '??', a final '.' -> '!!' on one sentence"""
    t = re.sub(r"!", "!!!", text)
    t = re.sub(r"\?", "??", t)
    if t == text:
        sents = _sentences(text)
        if not sents:
            return text
        i = rng.randrange(len(sents))
        sents[i] = re.sub(r"[.।]$", "!!", sents[i]) if re.search(r"[.।]$", sents[i]) else sents[i] + "!!"
        t = " ".join(sents)
    return t


def ellipsis(text, row, rng):
    """trailing-off style: sentence-final full stops become '...' (or '…')"""
    mark = rng.choice(["...", "…"])
    sents = _sentences(text)
    out = [re.sub(r"(?<=[^\d\s.])\.$", mark, s) if not _ABBR_END.search(s) else s for s in sents]
    return " ".join(out)


def pipe_danda(text, row, rng):
    """a typed pipe for the danda, with spaces (Devanagari replies only)"""
    return re.sub(r"\s*।", " |", text)


PERTURBATIONS = {"bold_facts": bold_facts, "allcaps": allcaps, "zero_width": zero_width, "fullwidth_digits": fullwidth_digits,
                     "native_digits": native_digits, "no_space_punct": no_space_punct, "bullets": bullets,
                     "smart_quotes": smart_quotes, "nbsp": nbsp, "crlf": crlf, "emoji": emoji, "newlines": newlines, "caps_run": caps_run,
                     "backticks": backticks, "en_dash": en_dash, "nfd": nfd, "chatbot": chatbot, "repeat_punct": repeat_punct,
                     "ellipsis": ellipsis, "pipe_danda": pipe_danda}
ORIGINAL_17 = tuple(PERTURBATIONS)[:17]                     # T1 / T2 pooled these; the last three were added after T2
FIRST_ELEVEN = ("bold_facts", "allcaps", "zero_width", "fullwidth_digits", "native_digits", "no_space_punct", "bullets",
                "smart_quotes", "nbsp", "crlf", "emoji")
