"""The renderer: tagger spans in, speakable text out.

    text = render(raw, labels, pair, word_native, name_translit)            # v16 / 14-class labels per whitespace word
    tagged, spans = render_tagging(tagging, word_native, name_translit)     # spans.Tagging (the input contract)

Per span (``spans.Span``, one per fact and one per plain word):

    1. the written core: the span's words, without the punctuation around it, a case ending glued onto its last word
       (4:30க்கு, 2024ல், 500-ko) set aside, native digits and dashes folded
    2. the reading language: the tagger's, but never another pair's native language (``reading_lang``); a class may fix it
       (codes are read in English)
    3. the class's fallback chain (``rules/common/<LEAF>.star`` klass(... chain=[...])), each link tried in order until one
       gives words: grammar (parse with the class grammar, read the value), resolver (short forms, names), trim (the
       grammar on the span without edge words that carry no digit), source_reader (opt-in), llm (the fallback reader), baseline
       (digits and capitals spelled). SHORT and TITLE get an llm link before baseline. With a reader loaded, a trim, parts or
       capitals reading that would leave a Latin, scale or currency word outside it is deferred to the reader: the first pass
       collects the failed and deferred spans, the reader reads them, and the reply is rendered again with its readings
    4. the reading, the set-aside ending glued back on

Plain words are said as written (plain.py). The items are joined into <hi>/<en>/<ta> spans, any digit or symbol left is
read in its span's language (``sweep``), and the language's tidy hook runs (Tamil sandhi). ``trace`` receives one record
per span: the link that read it, the productions and reader cases behind it, the value, the other parses.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from frontend import settings
from frontend.common import scripts
from frontend.common.reading import tables
from frontend.common.reading.tokens import (
    UNIT_DOT,
    ascii_digits,
    pre_clean,
    split_punct,
)
from frontend.common.reading.tokens import split_fact_punct as _split_fact_punct_rx
from frontend.common.scripts import ANY as _ANY_NATIVE
from frontend.common.scripts import CODES, CODES_RE, NATIVE
from frontend.common.name_reader import own_dot
from frontend.common.short_forms import starts_sentence
from frontend.renderer import plain
from frontend.renderer.engine import Context, NoCase, engine
from frontend.renderer.spans import Span, Tagging, from_labels

_GLUED_NATIVE = re.compile(r"^(.*[A-Za-z0-9%)\]./₹$])-?((?:" + _ANY_NATIVE + r")+)([,.?!;:]*)$")
TAG_RE = re.compile(r"</?(?:" + CODES_RE + r")>")


_SHORT_DOT = re.compile(r"(?i)(?:" + scripts.lex_alt("dotted_abbr") + r")\.$")                 # rules/en/text.star
_SHORT_DOT_WORD = re.compile(r"(?i)(?:^|[^a-z])(?:" + scripts.lex_alt("dotted_abbr") + r")\.$")
# a dot the fact keeps (also a full stop when a sentence starts after it): p.a. a.m. etc. cr. and the short forms that can end a sentence (Govt. Ltd.)
_ABBR_END = re.compile(r"(?i)(?:^|[^a-z])(?:" + scripts.lex_alt("abbr_kept_dot") + "|" + scripts.lex_alt("abbr_final") + r")\.$")
_END_MARK = re.compile(r"[" + scripts.mark_class("!?;:,॥…") + r"]$|[\"')\]”’]$")             # the sentence marks come from the registry
_ELLIPSIS_FREE_DOT = r"(?<!\.)\.(?!\.)"                                       # a single dot: an ellipsis stays one mark


def _break_stops(raw: str) -> list[str]:
    """The reply's words; a line break is a sentence boundary (the sanitizer's rule), written as a full stop on the last word of
    the line when it has no mark, so the word count (and the labels) stay."""
    if "\n" not in raw:
        return raw.split()
    words = []
    for line in raw.split("\n"):
        ws = line.split()
        if ws and not _END_MARK.search(ws[-1]):
            ws[-1] += "."
        words += ws
    return words


def split_fact_punct(text: str):
    """The regex frontend's split_fact_punct, except that 'cr' / 'rs' / 'no' keep the dot only as a whole word (Rs.,
    5 cr.): the regex one also takes the sentence's full stop of 'hours.', 'years.', 'dollars.'."""
    core, p = _split_fact_punct_rx(text)
    if _SHORT_DOT.search(core) and not _SHORT_DOT_WORD.search(core):
        core, p = core[:-1], "." + p
    return core, p


def detag(s: str) -> str:
    return re.sub(r"\s+", " ", TAG_RE.sub(" ", s)).strip()


def script_lang(text: str):
    for code, cls in NATIVE.items():
        if re.search(cls, text):
            return code
    return None


def reading_lang(lang: str, pair: str, fixed: str | None = None) -> str:
    """The language a span is read in: the class's fixed language, else the tagger's; a native language of another pair
    is read in the pair's own language, or in English where the pair's language says so (other_native_as_english)."""
    plang = scripts.of_pair(pair or "hi-en")
    if fixed:
        return fixed
    if lang not in CODES:
        return plang
    if lang != "en" and lang != plang:
        return "en" if engine().languages[plang].get("other_native_as_english") else plang
    return lang


def _hyphen_suffixes():
    return {s.lower() for s in scripts.lex_rows("glued_ending")}                  # rules/<code>/text.star


def split_ending(core: str):
    """(core, ending): a case ending glued onto the last word of a fact (4:30க்கு, 2024ல், OTPக்கு, 500-ko, mani-kku)."""
    m = _GLUED_NATIVE.match(core)
    if m and re.search(r"[\dA-Za-z]", m.group(1)):
        return m.group(1), m.group(2)
    m = re.fullmatch(r"(.*[\dA-Za-z%).])-([A-Za-z]+)", core)
    if m and m.group(2).lower() in _hyphen_suffixes():
        return m.group(1), m.group(2)
    m = re.fullmatch(r"(.*\S)-((?:" + _ANY_NATIVE + r")+)", core)                # லட்சம்-ஐ: an ending after a hyphen
    if m:
        return m.group(1), m.group(2)
    return core, ""


# -------------------------------------------------------------------------------------------------- baseline reading
_FB_PIECE = re.compile(r"[0-9]{1,3}(?:,[0-9]{2,3})+(?:\.[0-9]+)?|[0-9]+\.[0-9]+|[0-9]+|[A-Za-z]+|[^\x00-\x7f\s]+|[+%&@#=]")


_TWO_LETTER_WORDS = frozenset(["to", "me", "in", "on", "of", "at", "by", "or", "is", "it", "as", "an", "if", "so", "no", "up", "do", "go", "we", "he", "my", "us", "be", "oh", "ok", "hi"])


def baseline_reading(text: str) -> str:
    """A fact nothing else read. No digit may reach the TTS, but words must survive: digit runs of 1-4 stay a number (the
    sweep reads it), longer ones digit by digit; a Latin word of 3+ letters that is not all capitals (Nov), a common two-letter word (to, me) stay words; other capitals and am / pm are spelled;
    native-script runs stay."""
    out = []
    t = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", ascii_digits(text))
    for m in re.finditer(r"\S+", t):
        for p in _FB_PIECE.findall(m.group(0)):
            if re.fullmatch(r"[0-9][0-9,]*\.[0-9]+|[0-9]{1,3}(?:,[0-9]{2,3})+", p):   # a decimal or a grouped number: the sweep reads it
                out.append(p)
            elif p.isdigit():
                out.append(p if len(p) <= 4 and not (p.startswith("0") and len(p) > 1) else " ".join(p))
            elif p.isascii() and p.isalpha():
                out.append(p if (len(p) >= 3 and not p.isupper()) or p.lower() in _TWO_LETTER_WORDS and not p.isupper() else " ".join(p.upper()))   # to, me, Nov stay words
            else:
                out.append(p)
    return " ".join(out) or text


# ------------------------------------------------------------------------------------------------------- safety nets
def _read_digits(text: str, lang: str) -> str:
    E = engine()

    def rd(m):
        d = m.group(0).replace(",", "")
        if "." in d:
            whole, _, frac = d.partition(".")
            if len(whole) < 16:
                return " " + E.read({"kind": "number", "n": float(d)}, lang) + " "
            pt = {"hi": "दशमलव", "ta": "புள்ளி"}.get(lang, "point")
            w_str = " ".join(E.read({"kind": "number", "n": int(c)}, lang) for c in whole)
            f_str = " ".join(E.read({"kind": "number", "n": int(c)}, lang) for c in frac)
            return f" {w_str} {pt} {f_str} "
        if len(d) >= 7 or (d.startswith("0") and len(d) > 1):
            return " " + " ".join(E.read({"kind": "number", "n": int(c)}, lang) for c in d) + " "
        return " " + E.read({"kind": "number", "n": int(d)}, lang) + " "
    return re.sub(r"\d+(?:,\d{2,3})*(?:\.\d+)?", rd, text)


_SPACE_MARKS = scripts.mark_class(",!?;:")


def _sweep_span(text: str, lang: str) -> str:
    t = re.sub(r"[₹]", " ", ascii_digits(text))
    t = _read_digits(t, lang)
    for sym, w in tables.symbol_words().get(lang, tables.symbol_words()["en"]).items():
        t = t.replace(sym, f" {w} ")
    t = re.sub(r"\s*/\s*", " ", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\s+([" + _SPACE_MARKS + r"])", r"\1", t)
    return t.strip()


def sweep(s: str) -> str:
    """Digits and symbols left anywhere are read in their span's language: no digit ever reaches the TTS."""
    def fix(m):
        lang, body = m.group(1), m.group(2)
        if not re.search(r"[\d₹%@&+#=/]", body):
            return m.group(0)
        return f"<{lang}>{_sweep_span(body, lang)}</{lang}>"
    return re.sub(r"<(" + CODES_RE + r")>(.*?)</\1>", fix, s, flags=re.DOTALL)


_NATIVE_SCRIPT = {"hi": "\u0900-\u097f", "bho": "\u0900-\u097f", "mr": "\u0900-\u097f", "ta": "\u0b80-\u0bff"}


def _said_in_reply(form: str, plang: str | None) -> bool:
    """a ``words_said`` form in a native script is said only in a reply of that script: पैसे in a Hindi reply, never inside a
    Tamil one (the Tamil voice would get Devanagari); a form in Latin letters, or any form in a reply without a native
    script (en-en) or of unknown language, is said as before"""
    rng = _NATIVE_SCRIPT.get(plang or "")
    if rng is None or not re.search(r"[^\x00-\x7f]", form):     # no native script (en-en), or a Latin form: said
        return True
    return bool(re.fullmatch(f"[{rng}]+", form))


def say_words(s: str, plang: str | None = None) -> str:
    """Each language's ``words_said`` (``language()`` in rules/<code>/): a written word said in another form wherever a
    span of that language has it, whatever its class (a fact's reading, a plain word, the fallback's words). English
    says paise as पैसे (Member A, 2 Dec). Whole words only, in any case: not inside paisewala, pAiSe2024 or an email.
    ``plang``: the reply's native language; a form in another native script is not said (a ta-en reply keeps paise)."""
    for code, L in engine().languages.items():
        words = {k: v for k, v in (L.get("words_said") or {}).items() if _said_in_reply(v, plang)}
        if not words:
            continue
        rx = re.compile(r"(?<![A-Za-z0-9@_])(" + "|".join(sorted(words, key=len, reverse=True)) + r")(?![A-Za-z0-9@_])",
                        re.IGNORECASE)
        s = re.sub(rf"(<{code}>)(.*?)(</{code}>)",
                   lambda m: m.group(1) + rx.sub(lambda w: words.get(w.group(1).lower(), w.group(1)), m.group(2)) + m.group(3),
                   s, flags=re.DOTALL)
    return s


def tidy(s: str, plang: str | None = None) -> str:
    s = say_words(re.sub(r"<(" + CODES_RE + r")>\s*</\1>\s*", "", s), plang)
    for code in CODES:
        fn = engine().tidy(code)
        if fn is not None:
            s = fn(s)
    return re.sub(r"[ \t]{2,}", " ", s).strip()


def _join(parts) -> str:
    spans = []
    for lang, text, att in parts:
        if not text:
            continue
        if spans and spans[-1][0] == lang:
            spans[-1][1] += ("" if att else " ") + text
        else:
            spans.append([lang, text, att])
    s = ""
    for k, (lang, text, att) in enumerate(spans):
        if k:
            s += "" if att else " "
        s += f"<{lang}>{text}</{lang}>"
    return s


# ------------------------------------------------------------------------------------------------------- the chain
class Renderer:
    """One reply. ``word_native``: native form per whitespace word (the transliterator's, None = keep);
    ``name_translit(core, lang)``: names; ``escalated``: {(i, j): (reading, reason, ms)} from the LLM link, filled before rendering."""

    def __init__(self, tagging: Tagging, word_native=None, name_translit=None, escalated=None, *, has_reader: bool = False):
        self.t, self.E = tagging, engine()
        self.words = list(tagging.words)
        self.pair = tagging.pair or "hi-en"
        self.plang = scripts.of_pair(self.pair)
        self.word_native = list(word_native or [])
        self.name_translit = name_translit
        self.escalated = escalated or {}
        self.has_reader = has_reader
        self.deferred = False
        self.shouting = plain.is_shouting(" ".join(self.words))
        self.records: list[dict] = []
        self.failed: list[Span] = []           # spans no rule could read (the LLM link's input)

    # --------------------------------------------------------------------------------------------- one span
    def read_span(self, s: Span):
        text = " ".join(self.words[s.i:s.j])
        lead, _, _ = split_punct(text)
        core, punct = split_fact_punct(text[len(lead):])
        lead_out = lead                                 # the marks before the fact, written back in front of the reading (not spoken)
        if s.leaf == "DATETIME" and lead in ("'", "’") and re.match(r"\d\d(?!\d)", core):
            core, lead_out = lead + core, ""            # '26: the apostrophe belongs to the year, it is not punctuation around it
        if s.leaf == "MEASURE" and punct[:1] in ('"', "″") and re.search(r"[0-9]$", core):
            core, punct = core + punct[0], punct[1:]    # 55": the double prime is the unit (inches), not a closing quote
        klass0 = self.E.classes.get(s.leaf) or self.E.classes["CARDINAL"]
        if lead.endswith("(") and "grammar" in klass0["chain"] and ")" in core \
                and any(self.E.grammar.parse(klass0["root"], pre_clean(c)) for c in (lead[-1] + core, split_ending(lead[-1] + core)[0])):
            core, lead_out = lead[-1] + core, lead[:-1]  # (022) 2683 4410: the bracket is part of the number, not around it
        core = pre_clean(core)
        before = ""
        whole = "grammar" in klass0["chain"] and bool(self.E.grammar.parse(klass0["root"], core))
        m = re.fullmatch(r"((?:" + _ANY_NATIVE + r")+[:.,]?)\s*([A-Za-z0-9₹+#*@].*)", core)
        if m and s.leaf != "PLAIN" and not whole and not self.E.lexicon_has("period", m.group(1).rstrip(":.,")):
            # पता:ABC12: a native word glued before the fact is a word (ரூ.500 is not; காலை 9 முதல் ... keeps its part of the day)
            before, core = m.group(1).rstrip(":.,"), m.group(2)
        ending = ""
        if not whole and not (before and self.E.grammar.parse(klass0["root"], core)):
            core, ending = split_ending(core)            # a glued case ending (4:30க்கு), unless the grammar reads it (₹1.5லட்சம்)
        klass = self.E.classes.get(s.leaf) or self.E.classes["CARDINAL"]
        fixed = None if s.attr in klass.get("free_attrs", ()) else klass.get("lang")
        reads_codes = self.E.languages.get(self.plang, {}).get("reads_codes")   # True (every value) or the value kinds (hi, ta: codes)
        if settings.current().codes == "en":
            reads_codes = None                           # RIME_CODES=en (the default): codes in English digit words; native = the book's reads_codes
        codes_native = fixed == "en" and s.leaf in ("PHONE", "ID") and bool(reads_codes)
        if codes_native:
            fixed = self.plang                           # the reply's language reads codes with its own digit words (hi, ta, te)
        lang = reading_lang(s.lang, self.pair, fixed)
        rec = {"i": s.i, "j": s.j, "leaf": s.leaf, "lang": lang, "attr": s.attr, "sub": dict(s.sub), "written": core, "tried": []}
        if codes_native and reads_codes is not True:
            rec["native_kinds"] = tuple(reads_codes)     # other kinds of a code span (a weekday range, a handle) are read in English
        items = None
        chain = list(klass["chain"])
        if s.leaf in ("SHORT", "TITLE") and "llm" not in chain and "baseline" in chain:
            chain.insert(chain.index("baseline"), "llm")
        for link in chain:
            name, _, arg = link.partition(":")
            got = getattr(self, f"_link_{name}")(s, core, lang, klass, rec, arg)
            rec["tried"].append(link)
            if got is not None:
                items, rec["link"] = got, link
                break
        if not items:                                    # no link read it, or one read nothing (a span of bare punctuation: `(`)
            items, rec["link"] = [(lang, baseline_reading(core), False)], "baseline"
        if codes_native:                                 # a code the reply's language reads (reads_codes) that came out in English
            items = [((x[0] if script_lang(x[1]) else "en"), *x[1:]) for x in items]
        if rec["link"] == "llm":                         # the reader read the span's words as written, glued word and ending
            before = ending = ""                         # included (days-ல -> நாட்கள் ல): adding them again doubles them
        if rec["link"] == "resolver:short_form":         # the resolver put every word's own ending back (Govt.-க்கு -> Government க்கு)
            ending = ""
        if ending:
            elang = script_lang(ending) or self.plang
            last = items[-1]
            glue = last[0] == elang and not re.search(r"[A-Za-z]$", last[1])   # not onto a Latin word trimmed off the span (date-க்குள்ள)
            items[-1] = (last[0], last[1] + ending, last[2]) if glue else last
            if not glue:
                items.append((elang, ending, False))
        if before:
            items.insert(0, (script_lang(before), before, False))
        rec["text"] = " ".join(x[1] for x in items)
        self.records.append(rec)
        stop = self.E.languages.get(items[-1][0], {}).get("full_stop") or "."   # a script with no book (രൂപ): a plain dot
        if s.leaf in ("TITLE", "SHORT") and punct.startswith("."):      # the short form's own dot, not a full stop
            punct = punct[1:]
        ends = starts_sentence(self.words[s.j] if s.j < len(self.words) else None)
        if s.leaf == "NAME" and punct.startswith(".") and not punct.startswith("..") and not ends \
                and own_dot(split_punct(self.words[s.j - 1])[1]):
            punct = punct[1:]                                           # Reliance Industries Ltd. ka, Ramesh Jr. ka: the word's own dot
        if punct.startswith(".") and not punct.startswith("..") and UNIT_DOT.search(core) and not ends:
            punct = punct[1:]                                           # mins. ke baad: the unit's own dot, no full stop
        elif starts_sentence(self.words[s.j] if s.j < len(self.words) else None, native=False) and not punct and _ABBR_END.search(text) \
                and not items[-1][1].endswith((".", stop)) and not _ABBR_END.search(self.words[s.j] if s.j < len(self.words) else ""):
            punct = "."                                                 # p.a. Next / a.m. Next: the dot is also the full stop (not Co. Ltd.)
        if stop != ".":
            punct = re.sub(_ELLIPSIS_FREE_DOT, stop, punct)
        items[-1] = (items[-1][0], items[-1][1] + punct, items[-1][2])
        if lead_out:
            items[0] = (items[0][0], lead_out + items[0][1], items[0][2])
        return items

    def _ctx(self, s, core, i=None, j=None):
        return Context(self.words, s.i if i is None else i, s.j if j is None else j, core, s)

    def _read_value(self, value, lang, s, core, rec, i=None, j=None):
        if rec.get("native_kinds") is not None and value.get("kind") not in rec["native_kinds"]:
            lang = "en"
        with self.E.trace() as ids:
            text = self.E.read(value, lang, self._ctx(s, core, i, j))
        rec["cases"] = list(ids)
        return text

    def _link_grammar(self, s, core, lang, klass, rec, arg, root=None):
        parses = self.E.grammar.parse(root or arg or klass["root"], core)
        if not parses:
            return None
        values = []
        for p in parses:
            if p.value not in values:
                values.append(p.value)
        rec.update(value=parses[0].value, rules=list(parses[0].ids), ambiguous=len(values) > 1,
                   others=values[1:4] if len(values) > 1 else [])
        try:
            text = self._read_value(parses[0].value, lang, s, core, rec)
        except (NoCase, KeyError, IndexError, ValueError, TypeError, AssertionError, ArithmeticError) as e:
            rec["reader_gap"] = f"{type(e).__name__}: {e}"[:160]
            return None
        return [(lang, text, False)] if text else None

    def _link_trim(self, s, core, lang, klass, rec, arg):
        """The span without edge words that carry no digit (the tagger took a word in: '15 Nov ko', 'baje tak'): the
        grammar reads the rest, the trimmed words are plain words."""
        if (s.i, s.j) in self.escalated:
            return None
        words = core.split()
        n = len(words)
        if n < 2:
            return None
        best = None
        for a in range(n):
            for b in range(n, a, -1):
                if (a, b) == (0, n) or any(re.search(r"\d", w) for w in words[:a] + words[b:]):
                    continue
                parses = self.E.grammar.parse(klass["root"], " ".join(words[a:b]))
                if parses and (best is None or b - a > best[1] - best[0]):
                    best = (a, b, parses[0])
        if best is None:
            return None
        a, b, p = best
        if self.has_reader:
            trimmed_ws = words[:a] + words[b:]
            has_ascii = any(re.search(r"[A-Za-z]", w) for w in trimmed_ws)
            en_tail_ok = a == 0 and lang == "en" and all(re.fullmatch(r"[a-z]{2,}", w) for w in words[b:])
            has_scale = any(self.E.lexicon_has(lx, w) for w in trimmed_ws for lx in ("scale_word", "currency", "minor_unit"))
            if (has_ascii and not en_tail_ok) or has_scale:
                self.deferred = True
                return None
        rec.update(value=p.value, rules=list(p.ids), trimmed=[words[:a], words[b:]])
        # the reader sees the words next to what it reads: a trimmed word is its neighbour (22.06.2025 | தேதியில), when the
        # span's words line up with the core's
        aligned = n == s.j - s.i
        try:
            text = self._read_value(p.value, lang, s, " ".join(words[a:b]), rec,
                                    *((s.i + a, s.i + b) if aligned else (None, None)))
        except (NoCase, KeyError, IndexError, ValueError, TypeError, AssertionError, ArithmeticError):
            return None
        side = lambda ws: [(script_lang(w) or ("en" if lang == "en" else self.plang), w, False) for w in ws]
        return side(words[:a]) + [(lang, text, False)] + side(words[b:])

    def _link_parts(self, s, core, lang, klass, rec, arg):
        """A range whose joiner is no range word (20 आ 6.7 लीटर, 20 and 30 kg: Bhojpuri 'and' between two numbers): one word
        without a digit between two parts, each read by the first of the classes named in ``arg`` (``parts:MEASURE+CARDINAL``)
        whose grammar parses it; the joiner is a plain word."""
        if (s.i, s.j) in self.escalated:
            return None
        words = core.split()
        roots = [r for r in arg.split("+") if r]
        for k in range(1, len(words) - 1):
            if re.search(r"[\d½¼¾⅓⅔]", words[k]) or not re.search(r"\w", words[k]):
                continue
            if self.has_reader and words[k].isascii() and lang != "en":
                self.deferred = True
                return None
            sides = []
            for part in (words[:k], words[k + 1:]):
                text = " ".join(part)
                got = next(((r, p) for r in roots for p in [self.E.grammar.parse(r, text)] if p), None)
                if got is None or not re.search(r"\d", text):
                    break
                sides.append((text, got[1][0].value))
            if len(sides) != 2:
                continue
            aligned = len(words) == s.j - s.i
            bounds = [(s.i, s.i + k), (s.i + k + 1, s.j)] if aligned else [(None, None)] * 2
            try:
                said = [self._read_value(v, lang, s, t, rec, *bd) for (t, v), bd in zip(sides, bounds)]
            except (NoCase, KeyError, IndexError, ValueError, TypeError, AssertionError, ArithmeticError):
                continue
            if not all(said):
                continue
            rec.update(value={"kind": "parts", "items": [v for _, v in sides]}, rules=[], parts_joiner=words[k])
            return [(lang, said[0], False), (script_lang(words[k]) or ("en" if words[k].isascii() else self.plang), words[k], False),
                    (lang, said[1], False)]
        return None

    def _link_source_reader(self, s, core, lang, klass, rec, arg):
        """Opt-in (RIME_SOURCE_READER=1): a MONEY span with native words is read literally (the literal money reader)."""
        if not settings.current().source_reader or s.leaf != "MONEY":
            return None
        from frontend.common.reading.tags.source_money import read_source_numbers
        said = read_source_numbers({"orig": core, "lang": lang, "tag": "MONEY"})
        return [(lang, said, False)] if said else None

    def _link_llm(self, s, core, lang, klass, rec, arg):
        got = self.escalated.get((s.i, s.j))
        if got is None:
            if s.leaf == "TITLE" and not re.search(r"[./&\dA-Za-z]", " ".join(self.words[s.i:s.j])):
                return None                                  # டாக்டர், திருமதி: already full spoken words
            self.failed.append(s)
            return None
        rec.update(llm_reason=got[1], llm_reading=got[0], llm_ms=got[2])
        return [(script_lang(got[0]) or lang, got[0], False)]

    def _link_baseline(self, s, core, lang, klass, rec, arg):
        if not re.search(r"[\d½¼¾⅓⅔₹$€£@#%]", core):        # no digit and no fact symbol: the tagger took in words
            return [(script_lang(w) or ("en" if w.isascii() else lang), w, False) for w in core.split()]
        return [(lang, baseline_reading(core), False)]

    def _link_resolver(self, s, core, lang, klass, rec, arg):
        if arg == "short_form":
            out, hits = [], 0
            for k in range(s.i, s.j):
                word, ending = self.words[k], ""
                bare, ending = split_ending(split_punct(word)[1])  # txn-க்கு, Govt.-ko: the short form, then its ending, as the
                if ending:                                         # span's own split does (the caller drops its copy: no doubling)
                    word = bare
                ws = self.words[:k] + [word] + self.words[k + 1:]
                exp = plain.short_form(ws, k, s.langs[k - s.i] if s.langs else lang, plain=False)
                # the English table only for a written abbreviation (a dot: Sh., Govt.); an undotted Hindi / Tamil word the tagger
                # called SHORT keeps its own language ("Tab tak" is तब तक, Tamil "Ur" is a village): homograph audit, 30 Nov
                if exp is None and (re.fullmatch(r"[A-Za-z/&]+\.[A-Za-z/.&]*", word.strip(",;:!?()\"'"))
                                   or re.fullmatch(r"[A-Z]{2,}", split_punct(word)[1] or "")):   # REF, TXN: an all-caps short form
                    exp = plain.short_form(ws, k, "en", plain=False)
                if exp is None:
                    if not re.fullmatch(r"[A-Za-z]{3,}", split_punct(word)[1] or ""):
                        return None
                    exp = split_punct(word)[1]                     # House No.: a whole word stays as written
                else:
                    hits += 1
                out.append((script_lang(exp) or ("en" if exp.isascii() else lang), split_punct(exp)[1] or exp, False))
                if ending:
                    out.append((script_lang(ending) or lang, ending, False))
            return out if hits else None
        if arg == "person":                                    # EMAIL.person: the name pieces of the local part are names
            if s.attr != "person" or not re.fullmatch(r"[^@\s]+@[^@\s]+", core):
                return None
            from frontend.renderer import codes
            items = []
            for kind, said in codes.person_parts(core):
                if kind == "name":
                    native = self._name(said)
                    items.append((script_lang(native) or "en", native, False))
                else:
                    items.append(("en", said, False))
            return items
        if arg == "letters_if_caps":
            if re.fullmatch(r"[A-Z]{2,6}", core):
                return [("en", " ".join(core), False)]
            raw_span = " ".join(self.words[s.i:s.j])
            if re.search(r"[./&\dA-Z]", raw_span):
                if (s.i, s.j) in self.escalated:
                    return None
                if self.has_reader:
                    self.deferred = True
                    return None
            return [(script_lang(core) or lang, core, False)]
        if arg == "name":
            return [(self.plang, self._name(core), False)]
        raise KeyError(f"no resolver {arg!r}")

    def _name(self, core):
        """A name in the reply's own script: the pipeline's transliterator, else the names table."""
        if self.name_translit is not None:
            return self.name_translit(core, self.plang)
        from frontend.common import names
        return names.native(core, self.plang)

    # --------------------------------------------------------------------------------------------- the reply
    def items(self):
        out, spans, k = [], list(self.t.spans), 0
        while k < len(spans):
            s = spans[k]
            got = self._compare(spans, k)
            if got is not None:
                out += got[0]
                k += got[1]
                continue
            w0 = split_punct(self.words[s.i])[1] if s.j == s.i + 1 else ""
            social = s.leaf != "EMAIL" and not (s.leaf == "ID" and re.search(r"\d", w0))   # #TKT8841 tagged ID: the ID reader (a code)
            if s.leaf == "PLAIN" or (social and re.match(r"[#@][A-Za-z]", w0) and plain.social(self.words[s.i])):
                got, used = plain.read_plain(self, spans, k)     # #RahulGandhi tagged a name: a hashtag all the same
                out += got
                k += used
                continue
            s, used = self._absorb(s, spans, k)
            out += self.read_span(s)
            k += used
        return out

    _COMPARE_LEAVES = ("CARDINAL", "MONEY", "MEASURE", "FRACTION")
    _TAIL_MARKS = re.compile(r"(.*?)([,.;:!?।…)\]\"'’”]*)$", re.DOTALL)

    def _compare(self, spans, k):
        """A comparison symbol (≥ ≤ ≠) before a number: ``≥ 18`` standing alone or glued (``≥18``). The language of the number
        reads it, the order is that language's (``table("comparison")``: ``order`` "after" puts the comparison word after the
        number, hi / ta: अठारह या उससे ज़्यादा; "before" says the language's symbol word first, en: greater than or equal to eighteen).
        -> (items, spans used) or None (a symbol with no number after it is a plain word: its ``symbols`` word)."""
        s = spans[k]
        word = self.words[s.i]
        if s.j != s.i + 1 or not word or word[0] not in self.E.comparison_symbols():
            return None
        sym, rest = word[0], word[1:]
        if rest:                                        # ≥18: the number is this span
            if s.leaf not in self._COMPARE_LEAVES or not re.match(r"[\d₹.]", rest):
                return None
            self.words[s.i] = rest
            try:
                items = self.read_span(s)
            finally:
                self.words[s.i] = word
            used = 1
        else:
            nxt = spans[k + 1] if k + 1 < len(spans) else None
            if nxt is None or nxt.leaf not in self._COMPARE_LEAVES:
                return None
            items, used = self.read_span(nxt), 2
        lang = script_lang(items[-1][1]) or items[-1][0]
        lang = lang if lang in self.E.languages else self.plang
        spoken = self.E.comparison(lang, sym)
        if spoken is None:
            return None
        order, said = spoken
        if order == "before":
            return [(lang, said, False)] + items, used
        text = items[-1][1]
        body, tail = self._TAIL_MARKS.match(text).groups()
        items[-1] = (items[-1][0], body, items[-1][2])
        items.append((lang, said + tail, False))
        return items, used

    def _absorb(self, s, spans, k):
        """A plain word right after the span that the class absorbs (a clock word, a date noun the tagger left out:
        9:30 | மணிக்கு) joins the span; -> (span, spans used)."""
        klass = self.E.classes.get(s.leaf) or {}
        if not klass.get("absorb") or k + 1 >= len(spans) or split_punct(self.words[s.j - 1])[2]:
            return s, 1
        nxt = spans[k + 1]
        if not (nxt.leaf == "PLAIN" or (nxt.leaf == s.leaf and nxt.j == nxt.i + 1 and not re.search(r"\d", self.words[nxt.i]))):
            return s, 1
        word = split_punct(self.words[s.j])[1]
        if any(self.E.lexicon_has(name, word) for name in klass["absorb"]):
            nxt = spans[k + 1]
            return Span(s.i, nxt.j, s.leaf, s.langs + nxt.langs[:1], s.sub, (s.conf + nxt.conf) if s.conf and nxt.conf else None), 2
        return s, 1

    def render(self) -> str:
        return tidy(sweep(_join(self.items())), self.plang)


# ------------------------------------------------------------------------------------------------------- entry points
def render_tagging(tagging: Tagging, word_native=None, name_translit=None, reader=None, trace: dict | None = None):
    """-> (tagged text, span records). ``reader`` (``frontend.fallback.Escalator``; None: no fallback): a first pass finds the
    spans no rule could parse, the reader reads those, and the second pass uses the readings through the ``llm`` link.
    With ``reader=None`` the text is the rules' alone. When the reader reads nothing (no failed span, or no reading came back) the
    first pass is the answer: a second pass would get the same inputs (``escalated`` empty)."""
    from frontend.renderer.engine import reading
    with reading(tagging.pair):
        return _render_tagging(tagging, word_native, name_translit, reader, trace)


def _render_tagging(tagging, word_native, name_translit, reader, trace):
    r = Renderer(tagging, word_native, name_translit, has_reader=reader is not None)
    tagged = r.render()
    if reader is not None and r.failed:
        escalated = _escalate(reader, tagging, r.failed)
        if escalated or r.deferred:
            r = Renderer(tagging, word_native, name_translit, escalated, has_reader=False)
            tagged = r.render()
    if trace is not None:
        trace.update(rendered=r.records, tagged=tagged, spans=[(s.i, s.j, s.leaf, s.lang, s.attr) for s in tagging.spans])
    return tagged, r.records


def _labels_of(tagging: Tagging):
    out = []
    for s in tagging.spans:
        for k in range(s.i, s.j):
            lang = s.langs[k - s.i] if s.langs else "en"
            out.append(lang.upper() if s.leaf == "PLAIN" else f"{'B' if k == s.i else 'I'}-{s.leaf}.{lang}")
    return out


def _escalate(reader, tagging, failed):
    words = list(tagging.words)
    labels = _labels_of(tagging)
    pfail = []
    for s in failed:
        leaf = s.leaf
        if leaf == "ID":
            surf = " ".join(words[s.i:s.j]).strip(" ,.;:!?()\"'[]")
            if surf and not re.fullmatch(r"[A-Za-z0-9-]+", surf):
                # An ID span that failed every ID/EMAIL grammar (`13 Pro+`, `COMVEX'23`, `X5.4-2012`) is not a bare code
                leaf = "CARDINAL" if re.search(r"\d", surf) else "SHORT"
                for k in range(s.i, s.j):
                    lang = s.langs[k - s.i] if s.langs else "en"
                    labels[k] = f"{'B' if k == s.i else 'I'}-{leaf}.{lang}"
        pfail.append((s.i, s.j, leaf))
    reqs = reader.decide(words, labels, tagging.pair, parse_fail=pfail)
    done = reader.read(reqs)
    return {(r["start"], r["end"]): (r["reading"], r["reason"], r["ms"]) for r in done if r.get("reading")}


def render(raw: str, labels: Sequence[str], pair: str, word_native: Sequence[str | None] | None = None,
           name_translit: Callable[[str, str], str] | None = None, trace: dict | None = None, attr_p=None, conf=None,
           reader=None, v14: bool | None = None) -> str:
    """Same arguments as the removed regex renderer's ``render``: labels per whitespace word (v16, or the 14-class gold;
    ``~attr`` suffixes read), plus the tagger's ``attr_p`` and ``conf`` per word when it gives them."""
    from frontend.renderer.engine import reading
    with reading(pair):                         # an unregistered language (bho-en) reads with its own book
        words = _break_stops(raw)
        if v14 is None:
            v14 = any("ABBREVIATION" in l for l in labels)
        tagging = from_labels(words, labels, pair, attr_p=attr_p, conf=conf, v14=v14)
        tagged, _ = render_tagging(tagging, word_native, name_translit, reader, trace)
        return detag(tagged)
