"""Rules-only tagger: the trained tagger's job with no model (the end-term "rules-only control", PS blocker A5).

Same interface and output as ``tagger.v7.V7Tagger`` (one v16 label per word: ``HI`` / ``EN`` / ``TA`` for a plain word, ``B-<LEAF>.<lang>`` /
``I-<LEAF>.<lang>`` for a span word, LEAF in ``shared.tags_v7.LEAVES``), so the planner, renderer and voice take it unchanged.
Every rule is a written shape; none looks at meaning. Subhead values stay ``default`` (attrs are all None): the renderer decides from the shape.

  facts      ``tagger.rule_chunker.chunk_facts``: AMT MONEY, TIME / DATE DATETIME, ID PHONE (all-digit phone shape) or ID, UPI / e-mail
             EMAIL, PCT MEASURE, NUM CARDINAL; a chunk with a range joiner (-, to, se, முதல்) is RANGE; a closing clock / date / unit word
             (baje, tareekh, மணி, days) joins the span; ``Q 4-digit-year`` of 19xx / 20xx alone is DATETIME; 3-5 digits next to dial / helpline /
             call is PHONE; ``dd-dddd dddd`` (STD code) is PHONE; a letters word before an ID number (UHID 4647) is LETTERS + ID
  ordinal    a number with an ending (1st 3rd, 5वां 10वीं, 3ஆம் 5ஆவது; the ending may be the next word) -> ORDINAL; with ko / tak / tareekh /
             தேதி after it a day of the month -> DATETIME
  fraction   ``a/b`` with a < b <= 8 -> FRACTION; ``a/b`` with a decimal a or b of 10 / 100, or that is not a day/month shape -> SCORE
             (after No. / number it is a house number -> ID); ``a:b`` that is not a clock time -> SCORE
  measure    a number followed by (or glued to) a unit from ``measure_units.tsv`` (5 kg, 10km, 20m, 4:30 ghante) -> MEASURE (the unit joins)
  letters    an all-capital Latin word of 2-6 letters that is a known acronym (``acronyms.tsv``, ``acronym_stats.tsv``) or, outside a SHOUTED
             reply, not an English or function word; minus the words said as words (PIN PAN SIM NASA ...); lowercase otp / upi / id
  title      a title from ``name_titles.tsv`` right before a name word (Latin capitalised, or a name of ``names.tsv`` in Devanagari / Tamil,
             or ALL CAPS in a shouted reply) -> TITLE, then the name words -> NAME; a capitalised title written with a dot and no name
             after it (``Dr.``) -> SHORT; a capitalised Latin word of ``names.tsv`` with no title -> NAME
  short      forms of kind ``abbr`` in ``short_forms.tsv`` (an English word is a short form only with its table dot); ``No.`` / ``nos`` only before a number
  language   plain word: script (Devanagari hi, Tamil ta); a Latin word is the pair's Indic language when in ``function_words.tsv``,
             else English when in ``en_words.txt``, else the Indic language. Span: ID PHONE EMAIL LETTERS en; TITLE / SHORT by script;
             a weekday range en; NAME the pair's Indic language; number spans by the "Reading language" rules of docs/components/tags_v7.md
             (native script or cue word -> native; AM / PM / hrs -> en; else the majority of the 2 plain words on each side, a tie to the next word).

    RuleTagger().decode([words], ["hi-en"])          # -> [dict(labels, attrs, attr_p, conf)] (the tag seam, tagger/__init__.py)
"""
from __future__ import annotations

import csv
import functools
import re
from types import SimpleNamespace

from shared.paths import FRONTEND_DATA
from tagger.rule_chunker import chunk_facts

_CHUNK_LEAF = {"AMT": "MONEY", "TIME": "DATETIME", "DATE": "DATETIME", "UPI": "EMAIL", "PCT": "MEASURE", "NUM": "CARDINAL", "ID": "ID"}
_RANGE = re.compile(r"\d\s*(?:-|–|to\b|se\b|से|முதல்)\s*\S*\d", re.IGNORECASE)
_DATE_SHAPE = re.compile(r"\d[/.\-]\d+[/.\-]\d")                  # 21-06-25, 15/08/2025: a date, not a range
_TRIM = ".,!?;:()\"'“”‘’"
_ORD_END = r"(?:st|nd|rd|th|वां|वाँ|वीं|वें|वा|ஆம்|ஆவது|வது)"
_DAY_CUES = {"ko", "tak", "tareekh", "को", "तक", "तारीख", "தேதி", "தேதியில்"}          # an ordinal day of the month (B1)
_CLOSERS = {"baje", "bje", "बजे", "tareekh", "तारीख", "தேதி", "ist"}                       # inside a clock / date span (B8)
_SAID_AS_WORDS = {"PIN", "PAN", "SIM", "NEFT"}                                                     # B16 / B17, plus the ``word`` rows of acronyms.tsv
_LOWER_LETTERS = {"otp", "upi", "id"}
_NOT_UNITS = {"bhk", "hourc", "age", "percent"}                    # BHK is LETTERS; மணி is a clock word; % is a PCT chunk
_WEEKDAY = r"(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*"
_ID_KEYS = {"pnr", "order", "awb", "ticket", "booking", "ref", "acct", "a/c", "account", "policy", "utr", "txn", "uhid"}   # a number after these is an ID
_NATIVE_CUES = {"baje", "bje", "ghante", "ghanta", "din", "dino", "naal", "mani", "rupaye", "rupay"}   # tags_v7 "Reading language" rule 1
_JOINERS = {"se", "tak"}                                         # se / tak joining a RANGE is a native cue (rule 1)
_DIAL = {"dial", "helpline", "call", "कॉल", "डायल", "हेल्पलाइन", "toll-free"}


def _rows(name):
    with open(FRONTEND_DATA / name, encoding="utf-8") as f:
        return list(csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t"))


def _raw(name):                                                    # a table with no header row
    with open(FRONTEND_DATA / name, encoding="utf-8") as f:
        return [l.rstrip("\n").split("\t") for l in f if l.strip() and not l.startswith("#")]


@functools.cache
def _tables():
    t = SimpleNamespace(fw={}, short=set(), number_only=set(), units=set())
    for r in _rows("function_words.tsv"):
        t.fw.setdefault(r["lang"], set()).add(r["roman"].lower())
    t.titles = {r["short"].lower(): r["dot_cue"] == "1" for r in _rows("name_titles.tsv")}
    t.titles.pop("st", None)                                       # St. is a street or a saint: SHORT (B3)
    with open(FRONTEND_DATA / "en_words.txt", encoding="utf-8") as handle:
        t.en = {l.strip() for l in handle if l.strip() and not l.startswith("#")}
    for c in _raw("short_forms.tsv"):                              # form, lang, spoken, when, kind (abbr / chat), on
        if len(c) >= 5 and c[4] == "abbr" and not c[0].startswith("re:"):
            if c[3] == "always":
                t.short.add(c[0].removeprefix("cs:").lower())
            else:                                                  # cue_or_num / num_*: a short form only before a number
                t.number_only.add(c[0].removeprefix("cs:").lower())
    for c in _raw("measure_units.tsv"):                            # id, aliases ("~" = stem, "!" = exact)
        if len(c) >= 2 and c[0] not in _NOT_UNITS:
            t.units |= {a.rstrip("!").lower() for a in c[1].split(",") if (len(a) > 1 or a in "mk") and not a.startswith("~") and " " not in a}
    t.months = {r[c].lower() for r in _rows("month_names.tsv") for c in ("en", "en_abbr", "hi", "ta")}
    t.cues = {r["word"].lower() for r in _rows("native_cue_words.tsv")} | _NATIVE_CUES
    acr = _raw("acronyms.tsv")
    t.said_as_words = _SAID_AS_WORDS | {c[0].upper() for c in acr if len(c) > 1 and c[1] == "word"}
    t.acronyms = {c[0].upper() for c in acr} | {c[0].upper() for c in _raw("acronym_stats.tsv") if len(c) > 3 and float(c[3]) >= 0.9}
    t.names_latin, t.names_native = set(), set()
    for r in _rows("names.tsv"):
        t.names_latin |= {x.lower() for x in r["latin"].split("|")}
        t.names_native |= {r["devanagari"], r["tamil"]}
    return t


def _script(w):
    if re.search("[A-Za-z]", w):
        return "latn"                                             # an English word with an Indic ending (meeting-ல) is Latin
    if re.search("[ऀ-ॿ]", w):
        return "hi"
    if re.search("[஀-௿]", w):
        return "ta"
    return None


def _day_cue(w):
    return w in _DAY_CUES or w.startswith("தேதி")


def _phone(s):
    if re.search("[A-Za-z#]", s):                                  # ORD-9612348211 is an order id
        return False
    d = re.sub(r"\D", "", s)
    if d.startswith("91") and len(d) == 12:
        d = d[2:]
    return (len(d) == 10 and d[0] in "6789") or (d.startswith("0") and 10 <= len(d) <= 12) or (d.startswith("1800") and len(d) in (10, 11))


def rule_labels(words: list[str], pair: str) -> list[str]:
    T = _tables()
    ilang, n = pair[:2], len(words)
    core = [re.sub(r"-[^\x00-\x7f]+$", "", w.strip(_TRIM)) for w in words]      # a glued Tamil suffix (1906-க்கு) is not part of the word
    low = [c.lower() for c in core]
    langs = []                                                     # plain-word language
    for w, c in zip(words, low):
        s, latin = _script(w), re.sub("[^a-z]", "", c)
        if s in ("hi", "ta"):
            langs.append(s)
        elif s == "latn":
            langs.append(ilang if latin in T.fw.get(ilang, ()) else "en" if latin in T.en or not latin else ilang)
        else:
            langs.append(ilang if langs and langs[-1] != "en" else "en")
    leaf, lang, group = [None] * n, [None] * n, [None] * n

    def put(i, j, k, lg=None):                                     # one span over words i..j-1 (a number span's language is filled in last)
        for t in range(i, j):
            leaf[t], lang[t], group[t] = k, lg, (i, k)

    free = lambda i, j: i >= 0 and j <= n and all(leaf[t] is None for t in range(i, j))
    near = lambda i, j, cues: any(low[t] in cues for t in (i - 1, j) if 0 <= t < n)
    # 1. word-shape spans (before the chunker, which would split "187/4" or "16:9" into two numbers)
    for i, c in enumerate(core):
        m = re.fullmatch(r"(\d+(?:\.\d+)?)/(\d+)(?:-[^\x00-\x7f]+)?", c)
        if m:
            a, b = float(m[1]), int(m[2])
            if i and low[i - 1] in ("no", "no.", "number", "नंबर", "எண்"):
                put(i, i + 1, "ID")                                # a house number
            elif "." not in m[1] and a < b <= 8:
                put(i, i + 1, "FRACTION")
            elif "." in m[1] or b in (10, 100) or not (1 <= a <= 31 and 1 <= b <= 12):   # else a day/month shape: the chunker (DATETIME)
                put(i, i + 1, "SCORE")
        m = re.fullmatch(r"(\d+):(\d+)", c)
        if m and not (len(m[2]) == 2 and int(m[1]) <= 24):         # not a clock time
            put(i, i + 1, "SCORE")
        if re.fullmatch(rf"{_WEEKDAY}\s?[-–]\s?{_WEEKDAY}", low[i]):
            put(i, i + 1, "RANGE", "en")
        elif re.fullmatch(r"\d{4}-\d{2}", c):                      # 2025-26
            put(i, i + 1, "RANGE")
        elif re.fullmatch(r"(?:\d{1,2}[A-Za-z]{3}\d{2,4}|[FA]Y\d{2})", c):    # 20JUL25, FY25
            put(i, i + 1, "DATETIME")
        elif re.fullmatch(r"[£€$]\s?\d[\d,.]*", c):
            put(i, i + 1, "MONEY")
        m = re.fullmatch(r"[\d.,]*\d\s?([^\W\d_]+)", c)            # 10km, 20m, 5k
        if m and (m[1].lower() in T.units or m[1] == "k") and free(i, i + 1):
            put(i, i + 1, "MEASURE")
        if re.fullmatch(r"\d+(?:\.\d+)?", c) and low[i + 1:i + 2] and low[i + 1] in ("se", "to", "से", "முதல்") and i + 2 < n \
                and re.fullmatch(r"\d+(?:\.\d+)?", core[i + 2]) and free(i, i + 3):       # 5 se 8: one RANGE with its joiner (A1)
            put(i, i + 3 + (i + 3 < n and low[i + 3] in T.units), "RANGE")
        if re.fullmatch(r"0\d{2,4}-\d{3,5}", c) and i + 1 < n and re.fullmatch(r"\d{3,5}", core[i + 1]) and free(i, i + 2):
            put(i, i + 2, "PHONE")                                 # 044-1054 0949
    # 2. fact chunks
    text = " ".join(words)
    ws, pos = [], 0
    for w in words:
        k = text.find(w, pos)
        ws.append((k, k + len(w)))
        pos = k + len(w)
    for c in chunk_facts(text):
        hit = [i for i, (a, b) in enumerate(ws) if a < c["end"] and b > c["start"]]
        if not hit or not free(hit[0], hit[-1] + 1):
            continue
        i, j = hit[0], hit[-1] + 1
        surface = text[ws[i][0]:ws[j - 1][1]]
        k = _CHUNK_LEAF.get(c["type"], "CARDINAL")
        if k == "ID" and _phone(surface) and not (i and low[i - 1] in _ID_KEYS):
            k = "PHONE"
        if k in ("CARDINAL", "ID", "DATETIME") and j - i == 1 and re.fullmatch(r"\d{3,5}", core[i]) and near(i, j, _DIAL):
            k = "PHONE"                                            # a dialled short number (B14)
        elif k in ("CARDINAL", "ID") and re.fullmatch(r"(?:19|20)\d\d", core[i]) and j - i == 1:
            k = "DATETIME"                                         # a bare year
        if k in ("CARDINAL", "MONEY", "DATETIME") and _RANGE.search(surface) and not _DATE_SHAPE.search(surface):
            k = "RANGE"
        if k == "ID" and j - i > 1 and re.fullmatch(r"[A-Z]{2,6}", core[i]) and re.fullmatch(r"[\d\s-]+", " ".join(core[i + 1:j])):          # UHID 4647: LETTERS + ID
            put(i, i + 1, "LETTERS", "en")
            i += 1
        if k in ("CARDINAL", "ID") and re.fullmatch(rf"\d{{1,3}}\s?{_ORD_END}", " ".join(core[i:j]), re.IGNORECASE):
            k = "DATETIME" if j < n and _day_cue(low[j]) else "ORDINAL"
        elif k == "CARDINAL" and j < n and re.fullmatch(_ORD_END, low[j]):         # "3 ஆம்": the ending is the next word
            k, j = ("DATETIME" if j + 1 < n and _day_cue(low[j + 1]) else "ORDINAL"), j + 1
        elif k in ("CARDINAL", "RANGE") and j < n and low[j] in T.units and free(j, j + 1):
            j, k = j + 1, ("RANGE" if k == "RANGE" else "MEASURE")                 # number + unit word: one MEASURE (a range keeps the unit)
        elif k == "DATETIME" and re.fullmatch(r"\d+[:.]\d+", core[j - 1]) and j < n and low[j] in T.units and free(j, j + 1):
            j, k = j + 1, "MEASURE"                                                # 4:30 ghante is a duration (B11)
        elif k == "DATETIME" and re.fullmatch(r"\d+:\d+", core[j - 1]) and low[j:j + 2] == ["மணி", "நேரம்"] and free(j, j + 2):
            j, k = j + 2, "MEASURE"
        if k == "MEASURE" and j - i > 1 and low[j - 1] in ("p.a.", "p.a"):         # 7.5% p.a.: the chunker's span minus the SHORT
            j -= 1
            put(j, j + 1, "SHORT", "en")
        if k in ("DATETIME", "RANGE") and j < n and (low[j] in _CLOSERS or low[j].startswith(("மணி", "தேதி"))) and free(j, j + 1):
            j += 1
        elif k == "CARDINAL" and j < n and low[j].startswith("மணி") and free(j, j + 1):
            k, j = "DATETIME", j + 1
        put(i, j, k)
    # 3. letters, titles + names, short forms
    caps = [ch for w in words for ch in w if ch.isascii() and ch.isalpha()]
    shouted = bool(caps) and sum(ch.isupper() for ch in caps) / len(caps) > 0.6
    name_word = lambda w: bool(re.fullmatch(r"[A-Z][a-z]+[,.]?", w) or (shouted and re.fullmatch(r"[A-Z]{2,}[,.]?", w) and w.strip(_TRIM).lower() not in T.en | T.fw.get(ilang, set())) or w.strip(_TRIM) in T.names_native)
    for i, c in enumerate(core):
        if leaf[i]:
            continue
        nxt = words[i + 1] if i + 1 < n else ""
        if c in _LOWER_LETTERS or (re.fullmatch(r"[A-Z]{2,6}", c) and c not in T.said_as_words and (
                c in T.acronyms or not shouted and (len(c) == 2 or low[i] not in T.en) and low[i] not in T.fw.get(ilang, ()))):
            put(i, i + 1, "LETTERS", "en")
        elif low[i] in T.titles and (c[:1].isupper() or shouted) and name_word(nxt) and free(i + 1, i + 2):
            put(i, i + 1, "TITLE", "en")
            j = i + 1
            while j < n and free(j, j + 1) and name_word(words[j]):
                j += 1
                if words[j - 1][-1] in ",.":
                    break
            put(i + 1, j, "NAME", ilang)                           # the name words are one span
        elif (words[i].endswith(".") or c == "Dr") and c[:1].isupper() and T.titles.get(low[i]):   # "Dr." with no name: SHORT
            put(i, i + 1, "SHORT", "en")
        elif (low[i] in T.short and ("." in words[i] or low[i] not in T.en)) or words[i].strip(_TRIM[1:]).lower() in T.short \
                or (low[i] in T.number_only and re.search(r"\d", nxt)):
            put(i, i + 1, "SHORT", "en" if _script(words[i]) == "latn" else (_script(words[i]) or "en"))
        elif re.fullmatch(r"[A-Z][a-z]+", c) and low[i] in T.names_latin:
            j = i + 1                                              # a first name; a capitalised word after it is the surname
            while j < n and free(j, j + 1) and re.fullmatch(r"[A-Z][a-z]+[,.]?", words[j]) and words[j - 1][-1] not in ",.":
                j += 1
            put(i, j, "NAME", ilang)
    # 4. number-span language (the other spans got theirs above)
    for i, k in sorted({g for g in group if g}):
        j = max(t for t in range(n) if group[t] == (i, k)) + 1
        if lang[i] is None:
            lang[i] = "en" if k in ("ID", "PHONE", "EMAIL") else _span_lang(words, low, langs, leaf, i, j, ilang, T)
        for t in range(i, j):
            lang[t] = lang[i]
    return [langs[i].upper() if leaf[i] is None else f"{'I' if i and group[i - 1] == group[i] else 'B'}-{leaf[i]}.{lang[i]}"
            for i in range(n)]


def _span_lang(words, low, langs, leaf, i, j, ilang, T):
    """a number span's language: native script or cue word -> native; AM / PM / hrs -> en; else the 2 nearest plain words per side"""
    n = len(words)
    after = low[j].strip(_TRIM) if j < n else ""
    inside = [w.strip(_TRIM) for w in low[i + 1:j]]
    if any(_script(w) in ("hi", "ta") for w in words[i:j]) or after in T.cues or any(w in T.cues or w in _JOINERS for w in inside):
        return ilang
    if re.search(r"(?<![a-z])(?:[ap]\.?m\.?|hrs?|hours)(?![a-z])", " ".join(low[i:j]) + " " + after):
        return "en"
    skip = lambda t: leaf[t] is not None or low[t] in T.units or low[t] in T.months or low[t] == "to"
    right = [langs[t] for t in range(j, n) if not skip(t)][:2]
    votes = [langs[t] for t in range(i - 1, -1, -1) if not skip(t)][:2] + right
    for lg in ("en", ilang):
        if votes.count(lg) > len(votes) - votes.count(lg):
            return lg
    return right[0] if right else ilang                            # a tie goes to the first word after the span


class RuleTagger:
    name = variant = "rules"

    def decode(self, replies: list[list[str]], pairs: list[str], ids=None) -> list[dict]:
        """the tag seam (``tagger.TagResult``): per reply dict(labels, attrs, attr_p, conf), one entry per word (attrs stay default; conf is 1.0: the renderer takes min(conf) as a number, None would crash it)"""
        return [{"labels": rule_labels(list(w), p), "attrs": [None] * len(w), "attr_p": [None] * len(w), "conf": [1.0] * len(w)}
                for w, p in zip(replies, pairs)]

    def tag(self, replies: list[list[str]], pairs: list[str], batch: int = 64, conf: bool = False):
        got = self.decode(replies, pairs)
        labs = [g["labels"] for g in got]
        return (labs, [g["conf"] for g in got]) if conf else labs
