"""The reading planner: decide what an ambiguous span MEANS, then hand the span renderer a written form with only that meaning.

    plan(words, labels, pair) -> Plan(words, labels, src, decisions)

Decisions the final tagger's labels do not settle and the span renderer would read wrong (frontend/planner/README.md):
D13 a short form whose expansion hangs on context (`Dr` debit / Drive, `St` Street, `Dt` District, `min` minimum / minutes),
D12 `5k` in a run or race (kilometres, also when the tagger called it money), D7 a clock-shaped duration (`2:15 ghante`,
`1:10 மணி நேரம்`), D14 a product / model / medicine number (`iPhone 15`, `Dolo 650`), and four label repairs that change a
label only: D15 mixed fraction, D16 Bhojpuri function word called a name, D17 head count called an ID, D18 dotted clock time.
Shape repairs (1 Dec, `repair_shapes`, before the deciders; RIME_SHAPE_REPAIRS=0 turns them and D27 off): D19 a dotted short form
called NAME (`Supdt.`, `Dr.` before a function word), D20 a Roman numeral after a heading word, D21 `23RD` called ID, D23 a 2-3
capital NAME that is spelled (no vowel, or the acronym tables spell it: `RJ`, `SBI`) and a lowercase acronym left plain (`pnr`),
D24 `4 lakh` + `50 thousand` split in two MONEY spans (never across a comma), D26 a `/` or `|` caught at the end of a code; and the
decider D27, a run time (`run 42:18`: minutes and seconds) unless a clock word or preposition is next to it (`9:45 pe`, `at 7:30`).
D7, D12 and D13 score the meanings (D14 needs one strong cue) from context cues (lexicons of the rule book,
frontend/renderer/rules/<lang>/planner.star, read through Engine.cue / Engine.phrase); when one wins by a margin
it rewrites the span into a form the renderer reads right (`debit`, `5 km`, `2 hours 15 minutes`). With no rewrite the
renderer's input is untouched, so the planner can only change the spans it decides. Slash scores (`130/85`, `7/10`) are not
here: the tagger's SCORE leaf and its relation attribute settle them (frontend/experiments/plan_spans).

`src[i]` is the index of the input word that new word i comes from (None for an inserted word), so per-word side data
(transliteration, attribute probabilities) can follow the rewrite. `decisions` records every decision with its cues.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import cache

from frontend.common import scripts
from frontend.renderer.engine import engine

from . import cues as C

LEAD = "([{\"'“‘«"
TRAIL_PUNCT = ",!?;:)]}\"'”’»…|।"


@dataclass
class Plan:
    words: list[str]
    labels: list[str]
    src: list[int | None]
    decisions: list[dict] = field(default_factory=list)


@dataclass
class Edit:
    i: int                      # first input word
    j: int                      # one past the last input word
    words: list[str]
    labels: list[str]
    decision: dict


def split(word: str):
    """'(Dr.,' -> ('(', 'Dr.', ','); '25m-ல' -> ('', '25m', '-ல'); 'mins-க்குள்ள' -> ('', 'mins', '-க்குள்ள')"""
    lead = len(word) - len(word.lstrip(LEAD))
    body = word[lead:]
    m = re.match(r"^(.*?)((?:-[^\s]*)?[" + re.escape(TRAIL_PUNCT) + r".]*)$", body)
    core, tail = m.group(1), m.group(2)
    if not core: core, tail = body, ""
    return word[:lead], core, tail


def _lang_of(label: str, pair: str) -> str:
    m = re.search(r"\.(" + scripts.CODES_RE + r")\b", label or "")
    if m: return m.group(1)
    if label in scripts.label_set(): return label.lower()
    return scripts.of_pair(pair)


def _label_of(word: str, pair: str) -> str:
    """the plain-word label of ``word``: the language of its script (a Devanagari word is HI, a Latin one EN)"""
    return (scripts.script_of(word) or scripts.of_pair(pair)).upper()


def _cls(label: str):
    m = re.match(r"^[BI]-([A-Z_]+)", label or "")
    return m.group(1) if m else None


class Ctx:
    def __init__(self, words, labels, pair):
        self.words, self.labels, self.pair = words, labels, pair
        self.E = engine()
        self.langs = self.E.cue_langs(pair)                 # en, hi, ta + the pair's language: today's union of cue words
        self.parts = [split(w) for w in words]
        self.low = [p[1].lower().rstrip(".") for p in self.parts]

    def core(self, i): return self.parts[i][1] if 0 <= i < len(self.words) else ""

    def lo(self, i): return self.low[i] if 0 <= i < len(self.words) else ""

    def tail(self, i): return self.parts[i][2] if 0 <= i < len(self.words) else ""

    def window(self, i, k=6, j=None):
        j = i + 1 if j is None else j
        return [self.low[x] for x in range(max(0, i - k), min(len(self.words), j + k)) if not i <= x < j]

    def has(self, lex: str, word: str, stem: bool = False) -> bool:
        """``word`` (a lower-cased core) is a row of lexicon ``lex`` (``stem``: or a native word with a case ending glued on)"""
        return self.E.cue(lex, word, stem, self.langs)

    def cue(self, lex: str, i, k=6, j=None) -> list[str]:
        return [w for w in self.window(i, k, j) if self.has(lex, w, True)]

    def is_function(self, w: str) -> bool:
        return w in C.function_table() or self.has("cue_function_extra", w)

    def is_name(self, i) -> bool:
        """a person's / saint's name: NAME label, or a Title-case word that is not a function word or a domain noun"""
        if not 0 <= i < len(self.words): return False
        if "NAME" in (self.labels[i] or ""): return True
        c = self.core(i)
        w = c.lower().removesuffix("'s")
        return bool(re.fullmatch(r"[A-Z][a-z]+(?:'s)?", c)) and not (
            self.is_function(w) or any(self.has(n, w) for n in (
                "cue_address", "cue_bank", "cue_medical", "cue_train", "cue_institution", "cue_doc_noun")))

    def is_capword(self, i) -> bool:
        """a place-like word before `St.` / `Dr.` / `Dt.`: NAME / LETTERS label, or a capitalised word that is not a function
        word. Native-script words count only with a NAME label (an unlabelled one is ordinary Hindi / Tamil)."""
        if not 0 <= i < len(self.words): return False
        c, cls = self.core(i), _cls(self.labels[i])
        if cls in ("NAME", "LETTERS"): return True
        if cls is not None: return False
        return bool(re.fullmatch(r"[A-Z][A-Za-z']+", c)) and not self.is_function(c.lower())

    def is_number(self, i) -> bool:
        c = self.lo(i)
        return bool(re.fullmatch(r"\d+(?:[.,]\d+)?", c)) or self.has("cue_number_word", c)

    def starts_date(self, i) -> bool:
        c = self.lo(i)
        return bool(re.match(r"^\d{1,4}[-/.]\d{1,2}([-/.]\d{2,4})?$|^\d{1,2}(st|nd|rd|th)?$", c)) or self.has("cue_month", c)


def _relabel(i, j, ctx, n, cls, lang):
    return [f"B-{cls}.{lang}"] + [f"I-{cls}.{lang}"] * (n - 1)


# ---- D13: short forms whose expansion hangs on context ------------------------------------------------------------------

BRANCHES = ("dr", "st", "dt", "min")                                           # the short forms this decider scores; which spellings are
GLUED = re.compile(rf"^([A-Za-z]+\.?)({scripts.ANY}+)$")                        # ambiguous is the short_sense lexicon.  'Drனு' -> 'Dr' + 'னு'


def _short_kind(ctx: Ctx, core: str):
    row = ctx.E.lexicon_value("short_sense", core)
    key = row.get("key") if row else None
    return key if key in BRANCHES else None


def _short_form(ctx: Ctx, i: int):
    core, _lo = ctx.core(i), ctx.lo(i)
    glued = ""
    if (g := GLUED.match(core)): core, glued = g.group(1), g.group(2)
    kind = _short_kind(ctx, core)
    if not kind: return None
    if kind != "min" and core.islower(): return None                         # 'dr' / 'st' lower-case: chat words, leave them
    cls = _cls(ctx.labels[i])
    if cls is None: return None                                                 # tagged plain: the tagger says it is a word (dr = डर)
    if cls == "LETTERS" and "." not in core + ctx.tail(i): return None         # ST category, DR site: the tagger's letters hold
    if cls in ("PHONE", "DATETIME", "RANGE") or (cls == "MONEY" and kind != "dr"): return None
    in_money = cls == "MONEY"
    if in_money and ctx.labels[i + 1:i + 2] and ctx.labels[i + 1].startswith("I-"): return None   # 'Dr' only as the span's last word
    tail = ctx.tail(i)
    after_open = not glued and not re.search(r"[,;:!?)\]]", tail)              # 'MG St., Mumbai': the comma ends the phrase
    before_open = not re.search(r"[,;:!?.)]$", ctx.words[i - 1]) if i > 0 else False
    nxt_name, prev_cap = after_open and ctx.is_name(i + 1), before_open and ctx.is_capword(i - 1)
    # a capitalised first word of the reply or a sentence (Hello Dr., Aapka St. Xavier) names no street (Drive / Street need a place)
    prev_place = prev_cap and i >= 2 and not re.search(r"[.!?।:]$", ctx.words[i - 2])
    nxt_fn = bool(glued) or ctx.is_function(ctx.lo(i + 1)) or tail.startswith("-")
    score, why = {}, {}
    def add(m, v, w): score[m] = score.get(m, 0) + v; why.setdefault(m, []).append(w)
    if kind == "dr":                                                            # renderer default: Doctor
        if nxt_name: add("doctor", 3, "name_after")
        if ctx.has("cue_medical", ctx.lo(i + 1), True): add("doctor", 3, "medical_after")
        elif ctx.cue("cue_medical", i, 4): add("doctor", 1, "medical")
        led = ctx.cue("cue_ledger", i, 5)
        if led: add("debit", 1 + min(2, len(led)), "ledger:" + ",".join(led[:3]))
        if ctx.has("cue_ledger_slot", ctx.core(i + 1)) or ctx.has("cue_money_word", ctx.lo(i - 1)) or in_money \
                or re.match(r"^[₹$]|^\d", ctx.core(i - 1)):
            add("debit", 2, "ledger_slot")
        if prev_place and not nxt_name: add("drive", 2, "place_before")
        if ctx.cue("cue_address", i, 5): add("drive", 1, "address")
        default = "doctor"
    elif kind == "st":                                                          # renderer default: Saint
        if nxt_name: add("saint", 3, "name_after")
        if ctx.has("cue_institution", ctx.lo(i + 2).removesuffix("'s")) or ctx.has("cue_institution", ctx.lo(i + 3)): add("saint", 1, "institution")
        if prev_place: add("street", 2.5, "place_before")
        if nxt_fn: add("street", 1, "function_after")
        if ctx.cue("cue_address", i, 5): add("street", 1, "address")
        default = "saint"
    elif kind == "dt":                                                          # renderer default: Dated
        if ctx.starts_date(i + 1): add("dated", 3, "date_after")
        if any(ctx.has("cue_doc_noun", ctx.lo(x)) for x in (i - 1, i + 1, i + 2)): add("dated", 2, "document")
        if prev_cap and _cls(ctx.labels[i - 1]) != "LETTERS" and not re.fullmatch(r"[A-Z]{1,3}", ctx.core(i - 1)):
            add("district", 2.5, "place_before")                                # 'DD Dt.' (demand draft dated): a code, not a place
        if ctx.cue("cue_address", i, 5): add("district", 1, "address")
        if ctx.has("cue_district_noun", ctx.lo(i + 1)): add("district", 3, "office_after:" + ctx.lo(i + 1))
        if after_open and i + 1 < len(ctx.labels) and "NAME" in (ctx.labels[i + 1] or ""): add("district", 2.5, "place_after")
        default = "dated"
    else:                                                                       # min
        if ctx.is_number(i - 1) and not re.fullmatch(r"\d+(?:\.\d+)?", ctx.lo(i - 1)):
            add("minutes", 3, "number_word_before")                             # '10 min' (digits) is a measure the renderer reads
        if ctx.has("cue_minimum_noun", ctx.lo(i + 1)): add("minimum", 3, "noun_after")
        if ctx.is_number(i + 1) or re.match(r"^[₹$]", ctx.core(i + 1)): add("minimum", 1, "amount_after")
        default = None
    if not score: return None
    best = max(score, key=score.get)
    rest = max([v for k, v in score.items() if k != best], default=0)
    if score[best] - rest < 1 or best == default: return None
    lang = _lang_of(ctx.labels[i], ctx.pair)
    if best == "minutes":                                                       # said in the reply's language (a .en word: English)
        word = _minute_word(ctx, "en" if lang == "en" else scripts.of_pair(ctx.pair))
    else:
        word = ctx.E.table("en", "short_expansion")[best]
    lab = _label_of(word, ctx.pair)
    lead, _, tail = ctx.parts[i]
    tail = tail.lstrip(".") if tail.startswith(".") and not tail.startswith("..") else tail
    return Edit(i, i + 1, [lead + word + glued + tail], [lab], {"decision": "D13", "form": core, "meaning": best, "why": why[best], "score": score})


def _minute_word(ctx: Ctx, code: str) -> str:
    """the term ``minute_word`` of language ``code``; a language without one says the English word"""
    try: return ctx.E.term(code, "minute_word")
    except KeyError: return ctx.E.term("en", "minute_word")


# ---- D12: `5k` / `10 k` in a run or race is kilometres ------------------------------------------------------------------------
# (the renderer reads `25m` / `5k` itself from MEASURE.glued; it misses only a race distance, more so when the tag says MONEY)

K_SUFFIX = re.compile(r"(?P<n>\d+(?:\.\d+)?)\s?[kK]")


def _race_k(ctx: Ctx, i: int):
    core = ctx.core(i); j = i + 1
    m = K_SUFFIX.fullmatch(core)
    if not m and re.fullmatch(r"\d+(?:\.\d+)?", core) and re.fullmatch(r"[kK]", ctx.core(i + 1)):
        m = K_SUFFIX.fullmatch(core + ctx.core(i + 1)); j = i + 2
    if not m or ctx.has("cue_steps", ctx.lo(j)) or ctx.has("k_count", ctx.lo(j)): return None   # '5k steps' / '10k followers' / '5k log': a count
    run = ctx.cue("cue_run", i, 5, j)
    if not run: return None
    lead, tail = ctx.parts[i][0], ctx.parts[j - 1][2]
    return Edit(i, j, [lead + m.group("n"), ctx.E.table("en", "planner_words")["km"] + tail], _relabel(i, j, ctx, 2, "MEASURE", _lang_of(ctx.labels[i], ctx.pair)),
                {"decision": "D12", "form": core, "meaning": "km", "why": ["run:" + ",".join(run[:3])], "score": {}})


# ---- D7: a clock-shaped duration (2:15 ghante, 2.30 mins) -----------------------------------------------------------------

@cache
def _clock_re():
    """`2:15`, `2.30`, `4:20hrs`: the hour, the minutes, and a unit glued on (the lexicon `clock_unit_glued`)"""
    units = sorted(engine().lexicons["clock_unit_glued"][0], key=len, reverse=True)
    return re.compile(r"(?P<h>\d{1,2})[:.](?P<m>[0-5]\d)(?P<u>" + "|".join(map(re.escape, units)) + ")?", re.IGNORECASE)


# `cue_duration`: words near an `h:mm hrs` that make it a length of time (wait 1:30 hrs, takes 2:30 hrs, 0:10 hrs delay), not a clock
# reading; without one the tagger's DATETIME stands (PNR ... 06:50 hrs, 16:30 hrs-க்கு, 2:30 hrs ke andar). Stems of native words match
# with a glued ending.


def _time_phrase(ctx: Ctx, i: int):
    """a unit of several words after the number that the language reads as one time span (`1:10 மணி நேரம்`): a multi-word row of
    `duration_hour` that names its language, whose `duration_style` is "time" -> (language, words)"""
    row = ctx.E.phrase("duration_hour", ctx.low, i, langs=ctx.langs)
    if not row or row[1] < 2: return None
    lang = row[0].get("lang")
    return (lang, row[1]) if lang and ctx.E.policy(lang, "duration_style") == "time" else None


def _duration(ctx: Ctx, i: int):
    core = ctx.core(i)
    m = _clock_re().fullmatch(core)
    if not m or _cls(ctx.labels[i]) in ("MONEY", "PHONE"): return None
    j, unit = i + 1, (m.group("u") or "").lower()
    if not unit and int(m.group("h")) < 13 and (tp := _time_phrase(ctx, i + 1)):
        return _duration_time(ctx, i, m, *tp)
    if not unit:
        nxt = ctx.lo(i + 1)
        if ctx.has("duration_hour", nxt) or ctx.has("duration_minute", nxt): unit, j = nxt, i + 2
    if not unit or ctx.has("cue_clock_word", ctx.lo(j)) or int(m.group("h")) >= 13: return None
    if ctx.has("after_unit_stop", ctx.lo(j)): return None
    body = ctx.tail(j - 1)[1:] if ctx.tail(j - 1).startswith("-") else ""
    if ctx.has("ending_at_cs", body) and not ctx.has("ending_within_cs", body): return None   # "hrs-க்கு": at 11:45 (but -க்குள் = within)
    if _cls(ctx.labels[i]) == "DATETIME" and not ctx.cue("cue_duration", i, 4, j):
        return None                                                            # 06:50 hrs the tagger called a time stays a clock; a span length needs a cue
    h, mi = m.group("h"), m.group("m")
    lang = _lang_of(ctx.labels[i], ctx.pair)
    W = ctx.E.table("en", "planner_words")
    big, small = (W["minutes"], W["seconds"]) if ctx.has("duration_minute", unit) else (W["hours"], W["minutes"])
    ws = [h, big, str(int(mi)), small] if int(mi) else [h, big]
    if int(h) == 0 and int(mi):
        ws = [str(int(mi)), small]                                            # 0:15 hrs: fifteen minutes, no zero hours
    lead, tail = ctx.parts[i][0], ctx.parts[j - 1][2]
    ws = [lead + ws[0]] + ws[1:-1] + [ws[-1] + tail]
    return Edit(i, j, ws, _relabel(i, j, ctx, len(ws), "MEASURE", lang),
                {"decision": "D7", "form": " ".join(ctx.words[i:j]), "meaning": "duration", "why": [f"unit:{unit}"], "score": {}})


def _duration_time(ctx: Ctx, i: int, m, lang: str, n: int):
    """`1:10 மணி நேரம்`: the renderer reads h:mm as one DATETIME span the spoken Tamil way (ஒரு மணி பத்து நிமிடம்,
    ஒன்றரை மணி நேரம்), but a span split before மணி doubles the மணி. Keep the words, make them one span; an h:mm that is
    not a half / whole hour drops the unit words (the reading already says மணி ... நிமிடம்). Reached for a language whose
    `duration_style` is "time" (rules/<lang>/planner.star)."""
    j = i + 1 + n
    whole = m.group("m") in ("00", "30")
    if "DATETIME" == _cls(ctx.labels[i]) == _cls(ctx.labels[i + 1]) == _cls(ctx.labels[j - 1]) and ctx.labels[i + 1].startswith("I-") and whole:
        return None                                                            # already one span (1:10 மணி நேரம் in one span: the unit words go, below)
    ws = ctx.words[i:j] if whole else [ctx.parts[i][0] + m.group(0) + ctx.parts[j - 1][2]]
    return Edit(i, j, ws, _relabel(i, j, ctx, len(ws), "DATETIME", lang),
                {"decision": "D7", "form": " ".join(ctx.words[i:j]), "meaning": "duration", "why": ["unit:" + " ".join(ctx.low[i + 1:j])], "score": {}})


# ---- D14: a product, model or medicine name with a number (iPhone 15, Galaxy S24, S24PLUS, Dolo 650, Boeing 737-800) ------
# The number is part of a name: said in English the way the name is said (fifteen, S twenty four plus, six fifty, seven
# thirty seven), not as a count in the reply's language and not digit by digit. The tagger's schema has no such value
# (ID: default, as_number, address), so the planner gives the span ID with the value `model`; the code readers say it
# (frontend/renderer/codes.say_model). Proposed as a tagger value for the next schema (docs/components/tags_v7.md).

GLUED_MODEL = re.compile(r"^(?P<pre>[A-Za-z]{1,3})(?P<n>\d{2,4})(?P<suf>[A-Za-z]*\+?)$")    # S24, A320neo, S24PLUS, X200
MODEL_NUMBER = re.compile(r"^\d{1,4}(?:\.\d{1,2})?(?P<dash>-\d{2,4})?(?P<suf>[A-Za-z]*\+?)$")   # 15, 650, 17.5, 737-800, 13Pro
# a model word written apart counts only in a name's case (Pro, Plus, SE): a lower-case 'se' is Hindi 'from', 'air' a word
def _suffix_word(ctx: Ctx, core: str) -> bool:
    """Pro, Plus+, SE, 5G, or a lone `+` (the case-sensitive lexicon `cue_suffix_word_cs`)"""
    return core == "+" or ctx.has("cue_suffix_word_cs", core.removesuffix("+"))
SKIP_CLS = ("MONEY", "DATETIME", "PHONE", "MEASURE", "EMAIL", "SCORE", "FRACTION", "ORDINAL", "NAME")


def _brand_shaped(w: str) -> bool:
    """CamelCase (iPhone, OnePlus, MacBook) or a lower-case start with capitals (iOS): a product name's shape"""
    return bool(re.fullmatch(r"[a-z]+[A-Z][A-Za-z]*|[A-Z][a-z]+[A-Z][A-Za-z]*", w))


def _model(ctx: Ctx, i: int):
    core, tail = ctx.core(i), ctx.tail(i)
    if re.match(r"^-\d{2,4}$", tail.rstrip(TRAIL_PUNCT + ".")):
        core = core + tail.rstrip(TRAIL_PUNCT + ".")                          # 737-800: split() took '-800' for an ending
    cls = _cls(ctx.labels[i])
    if cls in SKIP_CLS:
        return None
    g, mnum = GLUED_MODEL.fullmatch(core), MODEL_NUMBER.fullmatch(core)
    if not (g or mnum):
        return None
    if cls == "RANGE" and not (mnum and mnum.group("dash")):
        return None                                                            # 6 se 8 kg: a range, never a model
    if cls == "ID" and (ctx.labels[i].startswith("I-") or _cls(ctx.labels[i + 1] if i + 1 < len(ctx.labels) else "") == "ID"
                        and ctx.labels[i + 1].startswith("I-")):
        return None                                                            # a piece of a longer code (MH12 AB 1234)
    if ctx.has("cue_count_noun", ctx.lo(i + 1)):
        return None                                                            # 10 tablets: a count
    if any(ctx.has(lx, ctx.lo(i + 1)) for lx in ("scale_word", "currency", "unit", "count_word")):
        return None                                                            # Samsung 3 din, Tata 500 crore, Apple 200 rupees: an amount
    prev, prev_lo = ctx.core(i - 1), ctx.lo(i - 1)
    if ctx.has("cue_label_word", prev_lo) or ctx.has("cue_money_word", prev_lo):
        return None                                                            # Section 21, Gate 12, Rs 650
    prev_named = bool(re.fullmatch(r"[A-Za-z][A-Za-z+]*", prev)) and (not ctx.is_function(prev_lo) or prev[0].isupper())
    why = []
    j = i + 1
    while j < len(ctx.words) and _suffix_word(ctx, ctx.core(j)) and j - i < 3:   # 13 Pro Max, S24 Ultra, 13 Pro+
        j += 1
    glued_suffix = (g.group("suf") if g else mnum.group("suf")).lower().rstrip("+")
    if ctx.has("cue_model_suffix", glued_suffix):
        why.append("model_suffix")                                             # S24PLUS, A320neo, 13Pro+
    elif j > i + 1 and prev_named and prev[0].isupper():
        why.append("model_suffix_word")                                        # Note 13 Pro, Galaxy S24 Ultra
    cap = lambda w: bool(w) and (w[0].isupper() or _brand_shaped(w))         # a brand is written as a name
    if prev_named and cap(prev) and (ctx.has("cue_brand", prev_lo) or _brand_shaped(prev)):
        why.append("brand_before:" + prev)
    elif prev_named and cap(ctx.core(i - 2)) and ctx.has("cue_brand", ctx.lo(i - 2)):       # Redmi Note 13, Galaxy Tab 9
        why.append("brand_before:" + ctx.core(i - 2))
    elif prev_named and cap(prev) and i > 0 and "NAME" in ctx.labels[i - 1] and ctx.labels[i - 1].endswith(".en"):
        why.append("name_before:" + prev)                                      # Dolo 650, Pantop 40: a NAME read in English
    if prev_named and prev[0].isupper() and (ctx.has("cue_medicine", ctx.lo(i - 2)) or ctx.has("cue_medicine", ctx.lo(i - 3))):
        why.append("medicine")                                                 # Tab. Dolo 650: the form word before the name
    if prev_named and prev[0].isupper() and ctx.cue("cue_product", i, 5):
        why.append("product")
    strong = [w for w in why if w != "product"]
    if not strong:
        return None                                                            # a cue word alone is not enough
    if cls == "RANGE" and not any(w.startswith("brand") for w in why):
        return None                                                            # 737-800 only after a brand
    if mnum and re.fullmatch(r"(19|20)\d\d", core) and not any(w.startswith("model") for w in why):
        return None                                                            # a year (Swift 2024)
    words = ctx.words[i:j]
    labels = ["B-ID.en~model"] + ["I-ID.en~model"] * (len(words) - 1)
    return Edit(i, j, words, labels, {"decision": "D14", "form": " ".join(words), "meaning": "model", "why": why, "score": {}})


# ---- D15-D18: label repairs (docs/plans/endterm_tagger_renderer_fixes.md R4-R6) -------------------------------------------
# The tagger's label is wrong in a way the words settle: a mixed fraction split in two spans, a Bhojpuri function word called a
# name, a head count called an ID, a dotted clock time called a number. Each decision changes a label only; the words stay.

def _lang_label(ctx: Ctx, i: int) -> str:
    return _lang_of(ctx.labels[i], ctx.pair)


def _mixed_fraction(ctx: Ctx, i: int):
    """D15: `3 1/2` tagged CARDINAL + FRACTION is one mixed fraction (साढ़े तीन), not 'तीन आधा'. A proper fraction only (a < b);
    nothing between the two words (no comma), and the whole number is a lone span (not a list item: `3, 1/2`)."""
    if i + 1 >= len(ctx.words) or ctx.labels[i].startswith("I-") or _cls(ctx.labels[i]) != "CARDINAL": return None
    if _cls(ctx.labels[i + 1]) != "FRACTION" or not ctx.labels[i + 1].startswith("B-"): return None
    if ctx.tail(i) or ctx.parts[i + 1][0] or not re.fullmatch(r"\d{1,3}", ctx.core(i)) or ctx.parts[i][0]: return None
    m = re.fullmatch(r"(\d{1,3})/(\d{1,3})", ctx.core(i + 1))
    if not m or not 0 < int(m.group(1)) < int(m.group(2)): return None        # improper (5/2) or zero: unchanged
    if i + 2 < len(ctx.words) and ctx.labels[i + 2].startswith("I-") and _cls(ctx.labels[i + 2]) in ("CARDINAL", "FRACTION"): return None
    lang = _lang_label(ctx, i)
    return Edit(i, i + 2, ctx.words[i:i + 2], [f"B-FRACTION.{lang}", f"I-FRACTION.{lang}"],
                {"decision": "D15", "form": " ".join(ctx.words[i:i + 2]), "meaning": "mixed_fraction", "why": ["cardinal+proper_fraction"], "score": {}})


def _bhojpuri_name(ctx: Ctx, i: int):
    """D16: a Bhojpuri / Awadhi function word (frontend/data/<language>_function_words.tsv) is never a name: NAME -> plain."""
    if _cls(ctx.labels[i]) != "NAME" or ctx.core(i) not in C.never_name(): return None
    return Edit(i, i + 1, [ctx.words[i]], [_label_of(ctx.core(i), ctx.pair)], {"decision": "D16", "form": ctx.words[i], "meaning": "plain", "why": ["bho_function_word"], "score": {}})


def _head_count(ctx: Ctx, i: int):
    """D17: a 4-5 digit ID with no ID cue before it, followed directly by a head-count noun (`12000 लोग`) or after a total word
    (`कुल 45000`), is a count: CARDINAL. Money is not this (the tagger has MONEY); a leading zero or letters keep the ID."""
    if _cls(ctx.labels[i]) != "ID" or ctx.labels[i].startswith("I-") or not re.fullmatch(r"[1-9]\d{3,4}", ctx.core(i)): return None
    if i + 1 < len(ctx.words) and ctx.labels[i + 1].startswith("I-") and _cls(ctx.labels[i + 1]) == "ID": return None
    if ctx.parts[i][0] or any(ctx.has("cue_id", ctx.lo(x), True) for x in range(max(0, i - 3), i)): return None
    after = ctx.has("cue_head_count", ctx.lo(i + 1), True) and not ctx.tail(i)
    total = ctx.has("cue_total", ctx.lo(i - 1), True)
    q = next((x for x in range(i + 2, min(i + 5, len(ctx.words))) if _cls(ctx.labels[x]) is not None), None)
    joined = (not ctx.tail(i) and ctx.has("cue_and", ctx.lo(i + 1)) and q is not None and _cls(ctx.labels[q]) in ("MEASURE", "MONEY", "CARDINAL")
              and not any(ctx.has("cue_id", ctx.lo(x), True) for x in range(max(0, i - 6), i)))      # `13447 आ (साथे में) 497 ग्राम`: two quantities
    if not (after or total or joined): return None
    if not after and (ctx.has("cue_money_word", ctx.lo(i + 1)) or ctx.has("cue_unit_after_number", ctx.lo(i + 1), True)): return None   # kul 1800 rupaye: money
    why = ["count_noun_after:" + ctx.lo(i + 1)] if after else ["total_before:" + ctx.lo(i - 1)] if total else ["and_quantity:" + ctx.lo(i + 1)]
    lang = _lang_label(ctx, q) if joined and not (after or total) else _lang_label(ctx, i)            # joined: the other quantity's language
    return Edit(i, i + 1, [ctx.words[i]], [f"B-CARDINAL.{lang}"],
                {"decision": "D17", "form": ctx.words[i], "meaning": "count", "why": why, "score": {}})


CLOCK_DOT = re.compile(r"^(?P<h>[01]?\d|2[0-3])\.(?P<m>[0-5]\d)$")


def _clock_shape(ctx: Ctx, i: int) -> bool:
    return 0 <= i < len(ctx.words) and bool(CLOCK_DOT.match(ctx.core(i))) and not ctx.parts[i][0]


def _dotted_clock(ctx: Ctx, i: int):
    """D18: `2.45` tagged CARDINAL (a decimal) next to a time cue (`baje`, `PM`, `सुबह`, `மணி` ...), or the end of a clock range
    (`2.45 se 4.30`), is a clock time. No cue, a unit / currency next to it, or minutes > 59: unchanged."""
    if _cls(ctx.labels[i]) != "CARDINAL" or ctx.labels[i].startswith("I-") or not _clock_shape(ctx, i): return None
    if i + 1 < len(ctx.words) and ctx.labels[i + 1].startswith("I-") and _cls(ctx.labels[i + 1]) == "CARDINAL": return None

    def unit_next(k):
        return (ctx.has("cue_unit_after_number", ctx.lo(k + 1), True) or ctx.has("cue_money_word", ctx.lo(k - 1))
                or ctx.has("cue_label_word", ctx.lo(k - 1)))
    if unit_next(i): return None
    cue = [ctx.lo(x) for x in (i - 2, i - 1, i + 1, i + 2) if ctx.has("cue_time", ctx.lo(x), True)]
    if not cue and (_clock_shape(ctx, i + 2) and ctx.has("cue_range_join", ctx.lo(i + 1)) and not unit_next(i + 2) or _clock_shape(ctx, i - 2) and ctx.has("cue_range_join", ctx.lo(i - 1)) and not unit_next(i - 2)): cue = ["range"]
    if not cue: return None
    return Edit(i, i + 1, [ctx.words[i]], [f"B-DATETIME.{_lang_label(ctx, i)}"],
                {"decision": "D18", "form": ctx.words[i], "meaning": "clock", "why": ["cue:" + cue[0]], "score": {}})


# ---- D19-D24: shape repairs (1 Dec, C2f-warm's losses against B_s4; no D22 / D25: the rule book's class chains do those) ----
# A label the words cannot have is replaced by the one they force, BEFORE the deciders run (so `Dr.` freed from NAME still reaches
# the short-form decider). Each repair fires on a shape the tagger got wrong and never on the gold labels (tests). RIME_SHAPE_REPAIRS=0
# turns the pass off.
ROMAN = re.compile(r"^(?:I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|XIII|XIV|XV|XVI|XVII|XVIII|XIX|XX)$")
ORD_CAPS = re.compile(r"^\d{1,3}(?:ST|ND|RD|TH)$")
_RTO_CODES = frozenset(["AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "WB"])
_VEH_PLATE = re.compile(r"^([A-Za-z]{2})[ -]?\d{1,2}[A-Za-z]?[ -]?[A-Za-z]{1,3}[ -]?\d{4}$")


def _vehicle_end(ctx: Ctx, i: int, j: int):
    """D31: `DL 3C AB 4567` split across two ID spans with `AB` tagged plain/letters between them -> one ID span."""
    for end in range(min(len(ctx.words), j + 3), j, -1):
        cand = " ".join(ctx.core(x) for x in range(i, end))
        m = _VEH_PLATE.fullmatch(cand)
        if m and m.group(1).upper() in _RTO_CODES:
            return end
    return None


def _span_end(labels, i):
    j = i + 1
    while j < len(labels) and labels[j].startswith("I-") and _cls(labels[j]) == _cls(labels[i]): j += 1
    return j


def _short_known(ctx: Ctx, i: int) -> bool:
    """`Supdt.` `Vill.` `Max.` `Dr.`: a dotted word the short-form table, the title table or the short-form decider knows"""
    from frontend.common import short_forms
    core, tail = ctx.core(i), ctx.tail(i)
    if not tail.startswith(".") or not re.fullmatch(r"[A-Za-z]{1,6}|[\u0900-\u097F]{1,2}", core): return False
    low = core.lower()
    if low in BRANCHES or ctx.has("short_sense", low) or ctx.has("dotted_abbr", low): return True
    toks = list(ctx.words)
    return any(short_forms.lookup(toks, i, la) is not None for la in ("en", "hi", "ta"))


def _title_word(ctx: Ctx, i: int) -> bool:
    return ctx.has("title", ctx.core(i).lower()) or ctx.has("title", ctx.lo(i))


def repair_shapes(words, labels, pair):
    """-> (labels, decisions): D19 lone dotted short form called NAME, D20 Roman numeral after a heading word called ID / LETTERS /
    NAME / SHORT, D21 `23RD` called ID, D23 a 2-3 capital word called NAME that no name table knows (and a lowercase acronym left
    plain), D24 `4 lakh` + `50 thousand` split in two MONEY spans. These need the words around the span (a heading word, the next
    span), so they are the planner's; a repair the span's own text settles is a class chain in the rule book instead: a FRACTION with a
    unit symbol or no fraction mark reads as MEASURE (rules/common/FRACTION.star), a vehicle number called DATETIME as an ID
    (DATETIME.star -> ID.star VEHICLE). Word lists: rules/<lang>/planner.star and the `title`, `scale_word`, `currency` lexicons."""
    labels = list(labels)
    if os.environ.get("RIME_SHAPE_REPAIRS", "1") == "0": return labels, []
    ctx = Ctx(words, labels, pair)
    out = []

    def put(i, j, new, d, why):
        for k in range(i, j): labels[k] = new[k - i]
        out.append(dict(decision=d, form=" ".join(words[i:j]), meaning=_cls(new[0]) or new[0], why=[why], score={}, at=i))

    i = 0
    while i < len(words):
        lab = labels[i]; cls = _cls(lab)
        e = _dimension_run(ctx, i) if lab.startswith("B-") and cls in ("SCORE", "CARDINAL", "MEASURE", "RANGE") else None
        if e and not (cls == "MEASURE" and _span_end(labels, i) >= e):                                                         # D28
            lang = _lang_of(lab, pair)
            put(i, e, [f"B-MEASURE.{lang}"] + [f"I-MEASURE.{lang}"] * (e - i - 1), "D28", "dimensions"); i = e; continue
        if lab.startswith("B-") and cls == "MONEY":
            j0 = _span_end(labels, i); sp = _split_amounts(ctx, i, j0)
            if sp: put(i, j0, sp, "D29", "amounts"); i = j0; continue                                                          # D29
        if lab.startswith("B-") and cls in ("CARDINAL", "MONEY") and not CUR_START.match(words[i]):
            j0 = _span_end(labels, i); e2 = _unit_after_number(ctx, i, j0)
            if e2:                                                                                                                # D30
                lang = _lang_of(lab, pair); put(i, e2, [f"B-MEASURE.{lang}"] + [f"I-MEASURE.{lang}"] * (e2 - i - 1), "D30", "number_unit"); i = e2; continue
        if not lab.startswith("B-"):
            if cls is None and ctx.has("cue_lower_acronym", ctx.core(i)) and ctx.core(i).islower():                       # D23 pnr
                put(i, i + 1, ["B-LETTERS.en"], "D23", "lower_acronym")
            i += 1; continue
        j = _span_end(labels, i); lang = _lang_of(lab, pair)
        text = " ".join(ctx.core(k) for k in range(i, j))
        if cls == "NAME" and _short_known(ctx, i):                                                                                # D19
            rest = labels[i + 1:j]                                       # `छ. शिवाजी`, `Dr. Vasuki` as one NAME: split the short form off
            if _title_word(ctx, i) and (rest or ctx.is_name(i + 1)): first, why = "B-TITLE.en", "title_before_name"
            elif ctx.lo(i) in BRANCHES: first, why = "B-SHORT.en", "short_sense"
            else: first, why = f"B-SHORT.{_label_of(ctx.core(i), pair).lower()}", "short_form"   # SHORT: a plain word reads only on=plain rows (tagger guard)
            put(i, j, [first] + (["B-" + rest[0][2:]] + rest[1:] if rest else []), "D19", why)
        elif cls == "TITLE" and j == i + 1 and ctx.lo(i) in BRANCHES and ctx.is_function(ctx.lo(i + 1)) and _cls(labels[i + 1] if i + 1 < len(words) else "") != "NAME":
            put(i, j, ["B-SHORT.en"], "D19", "title_before_function_word")                       # `palm grove Dr. Wale flat`: no name follows
        elif cls in ("ID", "LETTERS", "NAME", "SHORT") and j == i + 1 and ROMAN.match(ctx.core(i)) and ctx.has("cue_roman_head", ctx.lo(i - 1), True):
            put(i, j, ["B-CARDINAL.en"], "D20", "roman_after:" + ctx.lo(i - 1))                                                # D20
        elif cls == "ID" and j == i + 1 and ORD_CAPS.match(ctx.core(i)):
            put(i, j, [f"B-ORDINAL.{lang}"], "D21", "ordinal_suffix")                                                          # D21
        elif cls == "ID" and _vehicle_end(ctx, i, j):
            ve = _vehicle_end(ctx, i, j)
            put(i, ve, [f"B-ID.{lang}"] + [f"I-ID.{lang}"] * (ve - i - 1), "D31", "vehicle_plate")                              # D31
            j = ve
        elif cls == "NAME" and re.fullmatch(r"[A-Z]{2,3}", ctx.core(i)) and not _person_word(ctx.core(i)) and _spelled_caps(ctx.core(i)):  # D23
            rest = labels[i + 1:j]                                       # `RJ Naved` as one NAME: RJ is spelled, Naved stays the name
            put(i, j, ["B-LETTERS.en"] + (["B-" + rest[0][2:]] + rest[1:] if rest else []), "D23", "capitals_no_name")
        elif cls in ("EMAIL", "ID", "PHONE") and j - i >= 2 and ctx.words[j - 1] in ("/", "|"):                                  # D26
            left = " ".join(ctx.words[i:j - 1])                          # `arjun89@upi / net banking`: the slash is 'or'
            keep = labels[i:j - 1] if re.search(r"[@\d]", left) else [_label_of(w, pair) for w in ctx.words[i:j - 1]]   # `call /`: no code at all
            put(i, j, keep + [_label_of("x", pair)], "D26", "separator_not_in_code")
        elif cls == "MONEY" and j < len(words) and labels[j].startswith("B-MONEY") and ctx.has("scale_word", ctx.lo(j - 1)) and "," not in ctx.tail(j - 1):
            k = _span_end(labels, j)
            currency = any(ctx.has("currency", ctx.lo(x)) or ctx.has("currency", ctx.core(x)[:1]) for x in range(j, k))
            if not currency and ctx.has("scale_word", ctx.lo(k - 1)) and ctx.lo(k - 1) != ctx.lo(j - 1):                          # D24
                put(i, k, labels[i:j] + ["I-" + l[2:] if n == 0 else l for n, l in enumerate(labels[j:k])], "D24", "lakh+thousand")
                j = k
        i = j
    return labels, out


DIM_SEP = {"x", "X", "×", "*"}
DIM_NUM = re.compile(r"^\d+(?:\.\d+)?$")
DIM_GLUED = re.compile(r"^\d+(?:\.\d+)?(?:[xX×*]\d+(?:\.\d+)?)+$")


def _length_unit(ctx: Ctx, k: int) -> bool:
    """word k is a unit of the unit table (cm, ft., mg ...). The renderer says 'by' for a length (lexicon dim_unit), 'times' otherwise."""
    if not 0 <= k < len(ctx.words): return False
    hit = ctx.E.lexicons["unit"][0].get(ctx.core(k)) or ctx.E.lexicons["unit"][0].get(ctx.core(k).lower())
    return bool(hit) and not ctx.has("dim_not_times", hit.get("unit", ""))           # x 5 days is a course, not a product


def _dimension_run(ctx: Ctx, i: int):
    """D28: `40 x 30 x 20 cm`, `40x30x20 cm`, `12 ft x 10 ft`, `2 x 500 mg` -> the end of a run of numbers joined by x / × (a unit
    may follow each number) that ends in a unit: one MEASURE. The taggers call `40 x 30 x 20` a SCORE and leave `cm.` outside it."""
    k, nums = i, 0
    if DIM_GLUED.match(ctx.core(i)): k, nums = i + 1, 2
    elif DIM_NUM.match(ctx.core(i)): k, nums = i + 1, 1
    else: return None
    while True:
        if _length_unit(ctx, k) and nums >= 2:
            if ctx.core(k + 1) in DIM_SEP and DIM_NUM.match(ctx.core(k + 2)): k += 1   # 12 ft x 10 ft: the unit after a middle number
            else: return k + 1
        if ctx.core(k) in DIM_SEP and (DIM_NUM.match(ctx.core(k + 1)) or DIM_GLUED.match(ctx.core(k + 1))):
            k += 2; nums += 1; continue
        if _length_unit(ctx, k) and nums == 1 and ctx.core(k + 1) in DIM_SEP: k += 1; continue
        return None


CUR_START = re.compile(r"^[(\[]?(?:₹|rs\.?|inr|\$|€|£)\s*\d", re.I)
ARITH = {"+", "-", "=", "–", "&"}
SAFE_SHORT_UNIT = {"w", "v"}                                       # one-letter units safe after a number (5 G, 4 K are not)
NOT_A_MEASURE = {"bhk"}                                             # 3 BHK: a flat type, spelled


def _split_amounts(ctx: Ctx, i: int, j: int):
    """D29: `₹2,499 (₹1,999 + ₹500` tagged one MONEY span -> one span per currency-marked amount; `+` / `=` between them are plain.
    None when the span holds one amount."""
    starts = [k for k in range(i, j) if CUR_START.match(ctx.words[k])]
    if len(starts) < 2 or starts[0] != i: return None
    lang = _lang_of(ctx.labels[i], ctx.pair); out, cur = [], None
    for k in range(i, j):
        if k in starts: out.append(f"B-MONEY.{lang}"); cur = k
        elif ctx.core(k) in ARITH or not ctx.core(k): out.append(lang.upper()); cur = None                     # `+` in the amounts' language
        else: out.append(f"I-MONEY.{lang}" if cur is not None else _label_of(ctx.words[k], ctx.pair))
    return out


ELECTRIC = {"v", "w", "volt", "volts", "watt", "watts", "kw", "kwh", "mah"}


def _unit_after_number(ctx: Ctx, i: int, j: int):
    """D30: a bare number followed by a unit of the table that the tagger spelled (LETTERS / SHORT: `5 CM`, `20 MP`, `45 W`), or a
    two-word MONEY span ending in an electrical unit (`220 V`) -> one MEASURE. A plain word after a number (12 units, 16.3 overs, 2 saal)
    and money words (12 LPA) are left alone."""
    if not DIM_NUM.match(ctx.core(i)): return None
    if j - i == 1 and j < len(ctx.words) and _cls(ctx.labels[j]) in ("LETTERS", "SHORT") and ctx.labels[j].startswith("B-"):
        k = j
    elif j - i == 2 and _cls(ctx.labels[i]) == "MONEY" and ctx.core(i + 1).lower() in ELECTRIC:
        k = i + 1
    else:
        return None
    u = ctx.core(k)
    hit = ctx.E.lexicons["unit"][0].get(u) or ctx.E.lexicons["unit"][0].get(u.lower())
    if not hit or (len(u) == 1 and u.lower() not in SAFE_SHORT_UNIT) or u.lower() in NOT_A_MEASURE: return None
    if len(u) == 1:                                                # v / w alone: a score (1 v 1, India 3 V 2) or wickets (5 W) as often as a unit
        nxt = ctx.core(k + 1) if k + 1 < len(ctx.words) else ""
        n = ctx.core(i).replace(",", "")
        if DIM_NUM.match(nxt) or not n.replace(".", "", 1).isdigit() or float(n) < 10: return None
    return k + 1


@cache
def _person_set():
    from frontend.common import names
    return {k.lower() for k in names.by_latin()}


def _person_word(w: str) -> bool:
    return w.lower() in _person_set()


def _spelled_caps(w: str) -> bool:
    """D23's test for a 2-3 capital word called NAME: spelled when it has no vowel (`RJ`, `MD`) or the acronym tables spell it
    (`SBI`, `ICU`, `IAS`); a capital word with a vowel and no such entry is a brand or a name said as a word (`JIO`, `OLA`, `OYO`,
    `RAM`), so the NAME stays (1 Dec audit)."""
    from frontend.common import lexicon
    if not re.search(r"[AEIOU]", w): return True
    a, s = lexicon.acronyms().get(w), lexicon.stats().get(w)
    return bool(a and a["reading"] == "spelled") or bool(s and s["caps"] >= 5 and s["ratio"] >= 0.8 and s["lower"] < 20)


RUN_TIME = re.compile(r"^(?P<m>[1-9]\d?):(?P<s>[0-5]\d)$")
CLOCK_BEFORE = {"at", "by", "around", "till", "until", "from", "@"}                                          # `arrives at 9:45`
CLOCK_AFTER = {"pe", "par", "pr", "ko", "tak", "पे", "पर", "को", "तक", "க்கு"}                                # `9:45 pe`, `9:45 க்கு`
CLOCK_SE = {"pehle", "pahle", "phle", "baad", "bad", "पहले", "बाद"}                                          # `9:45 se pehle`


def _run_time(ctx: Ctx, i: int):
    """D27: `42:18` near a run word (run, race, marathon, 5km ...; lexicon cue_run) with no clock cue next to it is a time taken:
    `42 minutes 18 seconds` (MEASURE). A time after a clock cue (`6:15 AM`, `subah 6:15`, `6:15 baje`) stays a clock; minutes 13 and
    up, or a run cue within 5 words, is required (`4:30` alone is ambiguous: unchanged)."""
    m = RUN_TIME.fullmatch(ctx.core(i))
    if os.environ.get("RIME_SHAPE_REPAIRS", "1") == "0": return None                        # part of the 1 Dec repair set (ablation switch)
    if not m or ctx.labels[i].startswith("I-") or _cls(ctx.labels[i]) in ("MONEY", "PHONE", "ID", "EMAIL", "RANGE", "SCORE"): return None
    if i + 1 < len(ctx.words) and ctx.labels[i + 1].startswith("I-"): return None
    if ctx.tail(i) and not ctx.tail(i).startswith((",", ".")): return None                                  # 6:27/km is a pace (renderer)
    near = [ctx.lo(x) for x in (i - 2, i - 1, i + 1, i + 2)]
    if any(ctx.has("cue_time", w, True) or ctx.has("cue_clock_word", w) for w in near): return None
    # `ride 9:45 pe aayegi`, `starts at 7:30`, `6:15 ko`, `9:45 க்கு`, `9:45 se pehle`: a clock, whatever run word is near (1 Dec audit)
    if ctx.lo(i - 1) in CLOCK_BEFORE or ctx.lo(i + 1) in CLOCK_AFTER or (ctx.lo(i + 1) == "se" and ctx.lo(i + 2) in CLOCK_SE): return None
    dist = any(re.fullmatch(r"\d+(?:\.\d+)?km", ctx.lo(x)) or (re.fullmatch(r"\d+(?:\.\d+)?k", ctx.lo(x)) and _cls(ctx.labels[x]) != "MONEY")
               for x in range(max(0, i - 5), min(len(ctx.words), i + 6)) if x != i)                  # `5k`, `21km`; a MONEY `50k` is no distance
    if not ctx.cue("cue_run", i, 5) and not dist: return None
    if int(m.group("m")) < 13 and not ctx.cue("cue_run", i, 3): return None
    W = ctx.E.table("en", "planner_words")
    ws = [ctx.parts[i][0] + m.group("m"), W["minutes"], str(int(m.group("s"))), W["seconds"] + ctx.tail(i)] if int(m.group("s")) else [ctx.parts[i][0] + m.group("m"), W["minutes"] + ctx.tail(i)]
    lang = _lang_of(ctx.labels[i], ctx.pair) if _cls(ctx.labels[i]) else _lang_label(ctx, i)
    return Edit(i, i + 1, ws, _relabel(i, i + 1, ctx, len(ws), "MEASURE", lang),
                dict(decision="D27", form=ctx.words[i], meaning="time_taken", why=["cue_run"], score={}))


DECIDERS = (_duration, _run_time, _race_k, _short_form, _model, _mixed_fraction, _bhojpuri_name, _head_count, _dotted_clock)


def plan(words, labels, pair) -> Plan:
    """-> the rewritten words / labels (see module doc). Words no decider claims come through unchanged. A label may carry
    the tagger's attribute (`B-ORDINAL.hi~fem`); the deciders read the class only, an untouched word keeps its label."""
    words, labels = list(words), list(labels)
    bare, repairs = repair_shapes(words, [l.split("~", 1)[0] for l in labels], pair)
    labels = [b if b != l.split("~", 1)[0] else l for b, l in zip(bare, labels)]       # a repaired word drops the tagger's attribute
    ctx = Ctx(words, bare, pair)
    edits, i = [], 0
    while i < len(words):
        e = next((e for d in DECIDERS if (e := d(ctx, i))), None)
        if e: edits.append(e); i = e.j
        else: i += 1
    p = apply_edits(words, labels, edits)
    p.decisions[:0] = repairs
    return p


def apply_edits(words, labels, edits) -> Plan:
    """splice non-overlapping edits (sorted by position; an edit overlapping an earlier one is dropped)"""
    out_w, out_l, src, k, kept = [], [], [], 0, []
    for e in sorted(edits, key=lambda e: e.i):
        if e.i < k: continue
        out_w += words[k:e.i]; out_l += labels[k:e.i]; src += list(range(k, e.i))
        out_w += e.words; out_l += e.labels; src += [None] * len(e.words); k = e.j     # new words: no transliteration
        kept.append(e)
    out_w += words[k:]; out_l += labels[k:]; src += list(range(k, len(words)))
    for x in range(len(out_l)):                                               # an I- left without its B- starts the span
        l = out_l[x]
        if l.startswith("I-") and (x == 0 or _cls(out_l[x - 1]) != _cls(l) or out_l[x - 1].split(".")[-1:] != l.split(".")[-1:]):
            out_l[x] = "B-" + l[2:]
    return Plan(out_w, out_l, src, [e.decision | {"at": e.i} for e in kept])
