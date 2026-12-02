"""Short forms -> spoken words ("A/c no." -> "account number", "govt" -> "government", "kr" (hi) -> "kar").
Table: frontend/data/short_forms.tsv. Rows are keyed by the token's spoken language, so a spelling can mean different things
per language (yr: only the hi row exists, "yaar"). Only near-certain forms are listed.

The tagger guard: a row marked ``on = tag`` is read only when the tagger called the word a short form (the SHORT / TITLE
resolver); a word the tagger left plain gets only the ``on = plain`` rows (``plain=True``): "tab tak" stays Hindi.

    expand(tokens, i, lang, plain=False)  -> expanded token (punctuation kept) or None
    expand_all(tokens, tags, langs)       -> tokens with PLAIN short forms expanded (plain rows only)
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from frontend.common import scripts
from shared.paths import FRONTEND_DATA

TABLE = FRONTEND_DATA / "short_forms.tsv"
LEAD = "([{\"'“‘«"
TRAIL = ",!?;:)]}\"'”’»…|"                      # "." handled separately: it can belong to the short form (no., p.a.)
NUM = re.compile(r"^[(\[]?[₹$]?\d")
_BREAK = re.compile(r"[,;!?)\]}|…।]")
WHEN = ("always", "cue_or_num", "num_next", "num_prev", "num_near")
# the cue words before a short form (a/c, ph, pnr ...) are the lexicon ``short_cue`` of rules/en/text.star


@lru_cache(maxsize=1)
def load(path: Path = TABLE):
    exact, family = {}, []
    lines = path.read_text(encoding="utf-8").splitlines()
    if path == TABLE:                                  # the per-language overlay (frontend/data/lang/<code>/short_forms.tsv, with a header row)
        from frontend.common.reading import tables
        lines += [l for p in tables.overlay_paths("short_forms") for l in p.read_text(encoding="utf-8").splitlines()]
    for line in lines:
        if not line.strip() or line.startswith(("#", "short\tlang\t")):
            continue
        parts = [p.strip() for p in line.split("\t")]
        short, lang, expansion, when, kind = parts[:5]
        on = parts[5] if len(parts) > 5 and parts[5] else "tag"      # an overlay row without the column is guarded
        assert lang in scripts.registry() and when in WHEN and kind in ("abbr", "chat") and on in ("tag", "plain"), line
        if short.startswith("cs:"):
            exact[("cs:" + short[3:], lang)] = (expansion, when, kind, on)
        elif short.startswith("re:"):
            family.append((re.compile(short[3:], re.IGNORECASE), lang, expansion, when, kind, on))
        else:
            assert (short, lang) not in exact, f"duplicate row: {line}"
            exact[(short.lower(), lang)] = (expansion, when, kind, on)
    return exact, family


def _split(tok: str):
    """'(A/c' -> ('(', 'A/c', ''); 'No.,' -> ('', 'No.', ','). The core keeps its dots."""
    lead = len(tok) - len(tok.lstrip(LEAD))
    body = tok[lead:]
    core = body.rstrip(TRAIL)
    return tok[:lead], core, body[len(core):]


def _short_cue(word: str) -> bool:
    return scripts.cue("short_cue", word)


def _holds(when, toks, i) -> bool:
    """Does the row's context condition hold for token i? A comma or a stop between the two words breaks the link (a
    colon does not: "No: 12345")."""
    if when == "always":
        return True
    core, trail = _split(toks[i])[1:]
    nxt = _split(toks[i + 1])[1] if i + 1 < len(toks) else ""
    prv, prv_trail = _split(toks[i - 1])[1:] if i > 0 else ("", "")
    num_next = not _BREAK.search(trail) and bool(NUM.match(nxt))
    num_prev = not _BREAK.search(prv_trail) and bool(re.fullmatch(r"[(\[]?[₹$]?\d[\d,.]*", prv))
    if when == "num_next":
        return num_next
    if when == "num_prev":
        return num_prev
    if when == "num_near":
        return num_next or num_prev
    of_next = core.endswith(".") and not _BREAK.search(trail) and nxt.lower() == "of"     # "No. of seats" (a bare "no of" may be chat)
    return num_next or of_next or _short_cue(prv.lower().rstrip("."))


# native-script words that continue a sentence after an abbreviation's dot (Hindi postpositions, Tamil particles) are the lexicon
# ``sentence_continuer`` of rules/<code>/text.star: "Pvt. Ltd. ने कहा", "10 mins. के बाद" keep no full stop


# abbreviations that can end a sentence ("... the Govt. Next ...") are the lexicon ``abbr_final`` of rules/en/text.star; every other one
# stands before the word it modifies (Syp. Ascoril, Dy. Collector, Sl. No.), so a capital after its dot is no sentence start
@lru_cache(maxsize=1)
def final_abbr() -> frozenset:
    return frozenset(scripts.lex_rows("abbr_final"))


def starts_sentence(nxt: str | None, native: bool = True) -> bool:
    """Does the word after an abbreviation's dot start a new sentence? End of text and a capitalised Latin word do; so does a
    native-script word that is no continuation (``native``); a lowercase word, a digit or a symbol does not."""
    if nxt is None:
        return True
    w = nxt.lstrip(LEAD)
    if not w:
        return False
    c = w[0]
    if c.isascii():
        return c.isalpha() and c.isupper()
    if scripts.block_of(c):                                      # an Indian script: no case, so a closed list of continuations
        return native and not scripts.cue("sentence_continuer", w.rstrip(TRAIL + scripts.sentence_marks()))
    return c.isalpha() and c.isupper()


def lookup(toks, i, lang, plain=False):
    """(expansion, dot_is_part_of_short, kind) for token i, or None. ``plain``: the tagger left the word plain, so only the
    ``on = plain`` rows count (a ``tag`` row for the spelling blocks it: "tab" tagged plain stays "tab")."""
    exact, family = load()
    core = _split(toks[i])[1]
    low = core.lower()
    for key, dotted in ((core, True), (core.rstrip("."), False)):   # case-sensitive rows first
        hit = exact.get(("cs:" + key, lang))
        if hit and key:
            exp, when, kind, on = hit
            if (on == "plain" or not plain) and _holds(when, toks, i):
                return exp, dotted and core.endswith("."), kind
            return None
    for key, dotted in ((low, True), (low.rstrip("."), False)):     # "no." row first, then "govt" + sentence dot
        hit = exact.get((key, lang))
        if hit and key:
            exp, when, kind, on = hit
            if (on == "plain" or not plain) and _holds(when, toks, i):
                return exp, dotted and low.endswith("."), kind
            return None
    bare = low.rstrip(".")
    for rx, la, exp, when, kind, on in family:
        if la == lang and rx.match(bare) and (on == "plain" or not plain) and _holds(when, toks, i):
            return exp, False, kind
    return None


def expand(toks, i, lang, plain=False):
    hit = lookup(toks, i, lang, plain)
    if hit is None:
        return None
    word, dot_in_short, kind = hit
    lead, core, trail = _split(toks[i])
    if core[:1].isupper() and word[:1].islower():
        word = word[0].upper() + word[1:]
    dots = len(core) - len(core.rstrip("."))
    if dots >= 2:                                 # "no..." keeps its ellipsis
        tail = core[len(core) - dots + (1 if dot_in_short else 0):]
    elif kind == "chat":                          # chat spelling: its dot is a full stop ("nhi. अरे")
        tail = "." if dots else ""
    else:                                         # abbreviation: one dot mid-sentence is its own dot ("Govt. ne")
        last = i == len(toks) - 1
        final = core.lower().rstrip(".") in final_abbr()  # "Govt. Hello": the dot is also the full stop
        sentence_end = final and (last or (lookup(toks, i + 1, lang, plain) is None and starts_sentence(toks[i + 1], native=False)))
        tail = "." if dots and ((not dot_in_short and (last or trail)) or (not trail and sentence_end)) else ""
    return lead + word + tail + trail


def expand_all(tokens, tags, langs):
    """Expand PLAIN tokens only (tags as plain names 'PLAIN' or BIO plain labels 'EN'/'HI'/'TA'), with the plain rows."""
    return [(expand(tokens, i, la, plain=True) or t) if g in ("PLAIN", "EN", "HI", "TA") else t
            for i, (t, g, la) in enumerate(zip(tokens, tags, langs))]
