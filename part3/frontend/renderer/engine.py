"""The book at run time: the compiled grammar, the lexicons, every language's readers, and the context a reader sees.

    from frontend.renderer.engine import engine
    E = engine()                                   # built once per process
    E.grammar.parse("MONEY", "₹2.5 cr")            # every whole parse of a span by a class grammar, best first
    E.read(value, "hi", ctx)                       # the words of a value in a language (its kind picks the reader)
    with E.trace() as ids: ...                     # the ids of every production and reader case used inside the block

A reader is an ordered list of cases (``rules/<lang>/*.star``): the first case whose ``when`` holds gives the words. Its
expressions see the value's fields, the language's number words and helper functions, the spoken lexicon lookups, and the
words around the span (``prev(k)``, ``next(k)``, ``prev_in(lexicon)``, ``next_in(lexicon)``, ``written``, ``attr``,
``attr_p(value)``), so agreement and "already written" decisions are declared, not coded.
"""
from __future__ import annotations

import contextlib
import contextvars
import importlib
import re
from collections import ChainMap
from functools import cache
from pathlib import Path
from types import SimpleNamespace

from frontend.common import scripts as SC
from frontend.renderer import lexicons as LX
from frontend.renderer.book import POLICY_DEFAULTS, RuleError, build
from frontend.renderer.expr import ExprError, compile_expr, compile_template, run
from frontend.renderer.grammar import Grammar
from frontend.renderer.values import range_lo

_TRACE: contextvars.ContextVar[list | None] = contextvars.ContextVar("renderer_trace", default=None)
_CTX: contextvars.ContextVar[Context | None] = contextvars.ContextVar("renderer_ctx", default=None)


# SCORE.relation of the tagger (shared/tags_v7.py) -> the relation words readers know (values.score)
RELATION_OF = {"for": "for", "out_of": "out_of", "by": "by", "ratio": "ratio", "versus": "none"}
_MARKS = ("approx", "neg", "plus", "mark")     # lib/shapes.star marked(): mark is lead_plus, plus_minus, lt, gt or at


class NoCase(ValueError):
    """No case of a reader matched its value."""


def fired(rule_id: str):
    out = _TRACE.get()
    if out is not None:
        out.append(rule_id)


class Env(ChainMap):
    def __missing__(self, key):
        return None


def _public(module_name: str) -> dict:
    mod = importlib.import_module(module_name)
    return {k: v for k, v in vars(mod).items() if callable(v) and not k.startswith("_") and not isinstance(v, type)}


def _join(parts, sep=" "):
    return sep.join(p for p in parts if p)


def _fail(message):
    raise AssertionError(message)


def _number_value(text):
    v = float(str(text).replace(",", ""))
    return int(v) if v.is_integer() else v


def _merge(*ds):
    out = {}
    for d in ds:
        if d:
            out.update(d)
    return out


GENERIC = {"int": int, "float": float, "str": str, "len": len, "abs": abs, "round": round, "min": min, "max": max, "list": list, "dict": dict,
               "tuple": tuple, "bool": bool, "sorted": sorted, "divmod": divmod, "any": any, "all": all,
               "is_int": lambda x: x is not None and float(x).is_integer(), "join": _join, "merge": _merge,
               "without": lambda d, *keys: {k: v for k, v in d.items() if k not in keys},
               "fail": _fail, "re_sub": re.sub, "matches": lambda p, s: s is not None and re.search(p, s) is not None,
               "fullmatch": lambda p, s: s is not None and re.fullmatch(p, s) is not None,
               "number_value": _number_value, "capitalised": lambda w: bool(w) and w[:1].isupper(),
               "has_digit": lambda w: bool(w) and re.search(r"\d", w) is not None, "kind_of": lambda v: v.get("kind") if isinstance(v, dict) else None,
               "is_native": SC.is_native, "script_of": SC.script_of}


# --------------------------------------------------------------------------------------------------------- context
_EDGE = r"^[^\w\u0900-\u0963\u0966-\u0DFF]+|[^\w\u0900-\u0963\u0966-\u0DFF]+$"   # punctuation (। too) at the edges; Indic vowel signs are not \w


class Context:
    """The words around a span, for readers: ``words`` (the reply's whitespace words), the span's ``i`` .. ``j``, its
    written ``core`` and the tagger's subclass distribution."""

    def __init__(self, words=(), i=0, j=0, written="", span=None):
        self.words, self.i, self.j, self.written, self.span = list(words), i, j, written, span

    def word(self, k, raw=False):
        w = self.words[k] if 0 <= k < len(self.words) else ""
        w = re.sub(_EDGE, "", w)
        return w if raw else w.lower()


def _ctx_functions(E: Engine) -> dict:
    def ctx():
        return _CTX.get() or Context()

    def prev(k=1):
        c = ctx()
        return c.word(c.i - k)

    def nxt(k=1):
        c = ctx()
        return c.word(c.j + k - 1)

    def prev_raw(k=1):
        c = ctx()
        return c.word(c.i - k, raw=True)

    def next_raw(k=1):
        c = ctx()
        return c.word(c.j + k - 1, raw=True)

    def prev_word(k=1):                         # the word as written, punctuation kept
        c = ctx()
        return c.words[c.i - k] if 0 <= c.i - k < len(c.words) else ""

    def in_lex(word, name):
        return bool(word) and E.lexicon_has(name, word)

    return {"prev": prev, "next": nxt, "prev_raw": prev_raw, "next_raw": next_raw, "prev_word": prev_word, "prev_in": lambda name, k=1: in_lex(prev(k), name),
                "next_in": lambda name, k=1: in_lex(nxt(k), name),
                "next_starts": lambda name, k=1: bool(nxt(k)) and E.lexicon_prefix(name, next_raw(k)),
                "written_text": lambda: ctx().written,
                "attr_p": lambda value: ctx().span.attr_p(value) if ctx().span is not None else 0.0,
                "span_attr": lambda: ctx().span.attr if ctx().span is not None else None}


# --------------------------------------------------------------------------------------------------------- readers
class Reader:
    def __init__(self, data: dict, functions: dict):
        self.id, self.args, self.otherwise = data["id"], data["args"], data["otherwise"]
        self.functions = functions
        self.fn = None
        if data.get("resolver"):
            mod, _, name = data["resolver"].partition(":")
            self.fn = getattr(importlib.import_module(mod), name)
        self.cases = []
        for c in data["cases"]:
            try:
                self.cases.append((c["id"], compile_expr(c["when"], c["id"]) if c.get("when") else None,
                                   [(n, compile_expr(src, c["id"])) for n, src in c.get("let") or []],
                                   compile_template(c["say"], c["id"]) if c.get("say") is not None
                                   else compile_expr(c["value"], c["id"])))
            except ExprError as e:
                raise RuleError(str(e)) from None

    def __call__(self, *args, **kwargs):
        if self.fn is not None:
            out = self.fn(*args, **kwargs)
            fired(self.id)
            return out
        inputs = dict(zip(self.args, args), **kwargs)
        first = inputs.get(self.args[0]) if self.args else None
        fields = dict(first, **inputs) if isinstance(first, dict) else inputs
        ctx = _CTX.get()
        extra = {"attr": ctx.span.attr if ctx and ctx.span is not None else None, "written": ctx.written if ctx else ""}
        lets: dict = {}
        env = Env(lets, fields, extra)                          # names are fields; calls are functions (expr.py)
        for cid, when, let, out in self.cases:
            if when is not None and not run(when, env, self.functions):
                continue
            for name, code in let:
                lets[name] = run(code, env, self.functions)
            result = run(out, env, self.functions)
            fired(cid)
            return re.sub(r"\s+", " ", result).strip() if isinstance(result, str) else result
        if self.otherwise == "none":
            return None
        raise NoCase(f"{self.id}: no case for {inputs}")


# ---------------------------------------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, data: dict):
        self.data = data
        self.order = data["order"]
        self.languages = {L["code"]: L for L in data["languages"]}
        self.classes = data["classes"]
        self.untagged = data["untagged"]
        self.examples = data["examples"]
        self.lexicons = {}
        self._by_lang = {}                      # lexicon -> (surface -> languages, stem -> languages); a row from a table has none
        for name, lx in data["lexicons"].items():
            rows, stems = dict(lx["rows"]), dict(lx.get("stems") or {})
            by, sby = {k: frozenset(v) for k, v in (lx.get("by_lang") or {}).items()}, \
                {k: frozenset(v) for k, v in (lx.get("stems_by_lang") or {}).items()}
            for src in lx["tables"]:
                r, s = LX.provide(src)
                for k, v in r.items():
                    rows.setdefault(k, v)
                    by.pop(k, None)             # a surface a data table lists is visible to every language
                stems.update(s)
                for k in s:
                    sby.pop(k, None)
            self.lexicons[name] = (rows, stems)
            self._by_lang[name] = (by, sby)
        self._cue_views = {}
        self.tables = {code: L.get("tables", {}) for code, L in self.languages.items()}
        self._lex_lower = {name: ({k.lower() for k in rows} if not name.endswith("_cs") else set(rows),
                                  tuple(stems)) for name, (rows, stems) in self.lexicons.items()}
        self._upper_only = {name: {k.lower() for k, v in rows.items() if isinstance(v, dict) and v.get("upper_only")}
                            for name, (rows, _) in self.lexicons.items()}
        self.grammar = Grammar(data, self.lexicons, self._parse_functions())
        self._functions = {code: self._language_functions(L) for code, L in self.languages.items()}
        self.readers = {code: {name: Reader(r, self._functions[code]) for name, r in L["readers"].items()}
                        for code, L in self.languages.items()}
        self.hooks = {code: {n: getattr(importlib.import_module(ref.partition(":")[0]), ref.partition(":")[2])
                             for n, ref in L["hooks"].items()} for code, L in self.languages.items()}

    # ---------------------------------------------------------------------------------------------- lexicons
    def lexicon_has(self, name: str, word: str) -> bool:
        keys, stems = self._lex_lower.get(name, (set(), ()))
        w = word if name.endswith("_cs") else word.lower()
        if w in self._upper_only.get(name, ()) and not word.isupper():
            return False                                    # an upper_only row (TRY) written in lower case (try)
        return w in keys or any(w.startswith(s) for s in stems)

    def lexicon_prefix(self, name: str, word: str) -> bool:
        """Does ``word`` start with a row of lexicon ``name`` (a case ending after it: ரூபாய்க்கு, order-க்கு) or one of its
        stems? A Latin row takes no Latin letters after it but a plural s (an English or romanised word: dur, duri, log, age,
        sar are not during, login, agent, sarkari; won is not won't), only a native ending (order-க்கு, letterல); a native row
        of two characters is a whole word (रु, ரூ are not रुका, ரூம்). An ``upper_only`` row matches only a word in capitals."""
        keys, stems = self._lex_lower.get(name, (set(), ()))
        w = word.lower()
        up = self._upper_only.get(name, ())

        def whole(k):
            rest = w[len(k):]
            if not k.isascii():
                return len(k) > 2 or not rest
            return rest in ("", "s") or rest[0] == "-" or not rest[0].isascii()
        return any(w.startswith(k) and whole(k) and (k not in up or word.isupper()) for k in keys) or any(w.startswith(s) for s in stems)

    def lexicon_value(self, name: str, word: str):
        rows, _ = self.lexicons[name]
        return rows.get(word) if word in rows else next((v for k, v in rows.items() if k.lower() == word.lower()), None)

    # ---------------------------------------------------------------------------------------------- cue lookups (E1, E2)
    def cue_langs(self, pair: str) -> frozenset:
        """The languages whose rows a planner lookup sees for a reply of ``pair``: en, hi and ta (today's union, so Hindi cue
        words still count in a Tamil reply and the other way round) plus the pair's matrix language. A new language's rows
        are visible only in its own pair."""
        return frozenset(("en", "hi", "ta", pair.split("-")[0]))

    def _cue_view(self, name: str, langs):
        key = (name, langs)
        view = self._cue_views.get(key)
        if view is None:
            rows, stems = self.lexicons.get(name, ({}, {}))
            by, sby = self._by_lang.get(name, ({}, {}))
            cs = name.endswith("_cs")
            seen = lambda k, table: langs is None or k not in table or bool(table[k] & langs)
            values, native, tokens = {}, [], {}
            for k, v in rows.items():
                if not seen(k, by):
                    continue
                low = k if cs else k.lower()
                values.setdefault(low, v)
                if not k.isascii() and len(k) > 2 and not any(c.isspace() for c in k):
                    native.append(low)
                tokens.setdefault(len(low.split()), {}).setdefault(tuple(low.split()), v)
            stem_rows = tuple((k if cs else k.lower(), v) for k, v in stems.items() if seen(k, sby))
            view = self._cue_views[key] = SimpleNamespace(values=values, native=tuple(native), stems=stem_rows, tokens=tokens)
        return view

    def cue(self, name: str, word: str, stem: bool = False, langs=None) -> bool:
        """Is ``word`` (a lower-cased core) a row of lexicon ``name``, or does it start with one of its declared stems?
        ``langs`` (codes, e.g. ``cue_langs(pair)``) keeps only rows a rule file of one of those languages declares (rows from
        data tables always count); None is every language, as ``lexicon_has``. ``stem=True`` adds the planner's native prefix
        rule (``cues.stem_in``): a non-ASCII word also matches a non-ASCII row of three or more characters that begins it."""
        if not word:
            return False
        view = self._cue_view(name, frozenset(langs) if langs is not None else None)
        w = word if name.endswith("_cs") else word.lower()
        if w in view.values or any(w.startswith(k) for k, _ in view.stems):
            return True
        return stem and not w.isascii() and any(w.startswith(k) for k in view.native)

    def phrase(self, name: str, words, i: int = 0, stem: bool = False, langs=None):
        """The longest row of lexicon ``name`` (rows may hold several words) that starts at ``words[i]``: ``(value, n)`` with
        ``n`` the words it covers, or None. ``words`` are lower-cased cores. ``stem=True`` lets each word of a row match as
        a prefix under the ``cue`` stem rule; a declared stem matches a single word."""
        view = self._cue_view(name, frozenset(langs) if langs is not None else None)
        cs = name.endswith("_cs")
        ws = [w if cs else w.lower() for w in words[i:i + max(view.tokens, default=1)]]
        for n in range(min(len(ws), max(view.tokens, default=1)), 0, -1):
            got = view.tokens.get(n, {})
            key = tuple(ws[:n])
            if key in got:
                return got[key], n
            if stem:
                for row, v in got.items():
                    if all(a == b or (not b.isascii() and not a.isascii() and len(a) > 2 and b.startswith(a)) for a, b in zip(row, key)):
                        return v, n
            if n == 1:
                for k, v in view.stems:
                    if ws[0].startswith(k):
                        return v, 1
        return None

    # ---------------------------------------------------------------------------------------------- policies, tables (E3, E4)
    def policy(self, code: str, key: str):
        """A language() policy with its default: ``translit`` False, ``duration_style`` "measure", ``letter_names`` {},
        ``sentence_marks`` full_stop + "." ; any other key as declared (None when not)."""
        L = self.languages[code]
        if key == "sentence_marks":
            return L["sentence_marks"] if "sentence_marks" in L else (L.get("full_stop") or "") + "."
        return L[key] if key in L else POLICY_DEFAULTS.get(key, None)

    def sentence_marks(self) -> str:
        """Every mark that ends a sentence in some language (the union of their ``sentence_marks``), in registry order."""
        out = []
        for code in self.languages:
            for ch in self.policy(code, "sentence_marks"):
                if ch not in out:
                    out.append(ch)
        return "".join(out)

    def table(self, code: str, name: str, default=None):
        """The ``table(name, ...)`` value a language declares (a KeyError without ``default``)."""
        t = self.tables.get(code, {})
        if name in t:
            return t[name]
        if default is not None:
            return default
        raise KeyError(f"{code}: no table {name!r} (declare table({name!r}, ...) in rules/{code}/)")

    def numerals(self, code: str):
        """The numerals adapter of language ``code`` (frontend/renderer/numerals.py)."""
        from frontend.renderer.numerals import for_language
        return for_language(self, code)

    # ---------------------------------------------------------------------------------------------- functions
    def _parse_functions(self) -> dict:
        from frontend.renderer.values import FUNCTIONS
        fns = dict(GENERIC, **FUNCTIONS)
        fns.update(currency_decimals=LX.currency_decimals, unit_flags=LX.unit_flags,
                   in_lex=lambda name, word: self.lexicon_has(name, word))
        return fns

    def _language_functions(self, L: dict) -> dict:
        code = L["code"]
        fns = {}
        if L.get("numerals"):
            fns.update(_public(L["numerals"]))
        for module in L.get("functions", []):
            fns.update(_public(module))
        from frontend.renderer.values import FUNCTIONS as VALUE_FUNCTIONS
        fns.update(GENERIC, **VALUE_FUNCTIONS)
        fns.update(_ctx_functions(self))
        fns.update(
            in_lex=lambda name, word: bool(word) and self.lexicon_has(name, word),
            unit_word=lambda u, plural=False, written=None: written if (written or "").lower() in (L.get("units_as_written") or ())
            else (L.get("units_said") or {}).get((written or "").lower().rstrip("."), [None, None])[1 if plural else 0]
            or LX.unit_word(u, code, plural, written),
            per_word=lambda u, written=None: LX.per_unit_word(u, code, written),
            unit_flags=LX.unit_flags,
            currency_words=lambda cur: LX.currency_words(cur, code),
            currency_decimals=LX.currency_decimals,
            scale_word=lambda sc: LX.scale_word(sc, code),
            month_name=lambda mo: LX.month_name(mo, code),
            weekday_name=lambda wd: LX.weekday_name(wd, code),
            title_word=LX.title_word,
            lex_value=lambda name, word: self.lexicon_value(name, word),
            term=lambda name: self.term(code, name),
            table=lambda name: self.table(code, name),
            table_get=lambda name, key, default=None: self.table(code, name, {}).get(key, default),
            read=lambda v: self.read(v, code),
            read_in=lambda lang, v: self.read(v, lang),
            use=lambda name, *a, **k: self.readers[code][name](*a, **k),
            has_reader=lambda name: name in self.readers[code],
            lang=lambda: code,
            read_each=lambda items: [self.read(x, code) for x in items],
            say_score=lambda parts, join, attr=None: self.say_score(parts, join, attr, code),
            range_lo=range_lo,
        )
        fns["each"] = lambda name, xs: [fns[name](x) for x in xs]       # each("ordinal", nth): a function by name over a list
        return fns

    def say_score(self, parts, join, attr, code):
        """A score in ``code``: every part a number, between two parts the language's word for the relation (``join``
        maps a relation to a word, or the reader ``score_join`` of the language when it declares one).

        The relation is the tagger's SCORE.relation (``attr``: for, out_of, by, ratio, versus) when it gives one: it replaces
        the guess from the written separator (values.score). ``versus`` is read as the numbers side by side (a result:
        2-1, three two), the reading a score written with a hyphen already has. Without a value (``attr`` None or default)
        the written separator decides; ``attr == "bp"`` is a blood-pressure word around the span (reader context)."""
        number = lambda n: self.read({"kind": "number", "n": n}, code)
        joiner = self.readers[code].get("score_join")
        forced = RELATION_OF.get(attr)
        if forced is not None:
            by = forced == "by" and all(p.get("sep") not in ("x", "×") for p in parts[1:])
            rels = [("x_by" if forced == "by" and p.get("sep") in ("x", "×") else forced) for p in parts[1:]]
        else:
            if attr == "bp" and len(parts) == 2 and float(parts[1]["n"]) <= 10:   # no blood pressure ends in 10 or less: 265/8 is wickets
                attr = None
            if len(parts) == 2 and parts[1]["rel"] == "by":                       # values.score: a blood pressure shape
                attr = "bp"
            by = attr == "bp" and len(parts) == 2 and parts[1]["rel"] in ("out_of", "for", "by")
            rels = ["by" if attr == "bp" and p["rel"] in ("out_of", "for") else p["rel"] for p in parts[1:]]
        if by and code == "en" and all(isinstance(p["n"], int) for p in parts):   # 132/67 by: one thirty two by sixty seven
            from frontend.renderer.codes import paired
            number = paired
        words = [number(parts[0]["n"])]
        for rel, p in zip(rels, parts[1:]):
            w = number(p["n"])
            if joiner is not None:
                words = joiner(rel, words, w)
            else:
                words = words + [join.get(rel, ""), w]
        return " ".join(x for x in words if x)

    def comparison_symbols(self) -> str:
        """The comparison symbols (≥ ≤ ≠) any language declares in ``table("comparison")``."""
        return "".join(sorted({k for t in self.tables.values() for k in t.get("comparison", {}).get("words", {})}))

    def comparison(self, code: str, sym: str):
        """How ``code`` says the comparison ``sym`` before a number: (order, words) from its ``table("comparison")``: order "after"
        (the words follow the number) or "before"; None when the language says none."""
        t = self.tables.get(code, {}).get("comparison", {})
        word = t.get("words", {}).get(sym)
        return (t.get("order", "before"), word) if word else None

    def term(self, code: str, name: str):
        terms = self.languages[code]["terms"]
        if name not in terms:
            raise KeyError(f"{code}: no term {name!r} in language.star")
        return terms[name]

    # ---------------------------------------------------------------------------------------------- reading
    def read(self, value: dict, lang: str, ctx: Context | None = None) -> str:
        """The words of ``value`` in ``lang``: the reader named after the value's kind."""
        if ctx is not None:
            token = _CTX.set(ctx)
            try:
                return self.read(value, lang)
            finally:
                _CTX.reset(token)
        kind = value.get("kind")
        readers = self.readers[lang]
        if any(value.get(m) for m in _MARKS):                                # marks around any value: the language's order
            inner = self.read({k: v for k, v in value.items() if k not in _MARKS}, lang)
            return readers["marks"](value, inner)
        if kind not in readers:
            raise NoCase(f"{lang}: no reader for kind {kind!r}")
        return readers[kind](value)

    def tidy(self, lang: str):
        return self.hooks.get(lang, {}).get("tidy")

    @staticmethod
    @contextlib.contextmanager
    def trace():
        ids: list = []
        token = _TRACE.set(ids)
        try:
            yield ids
        finally:
            _TRACE.reset(token)


_LANG = contextvars.ContextVar("renderer_unregistered_language", default=None)


def _root() -> Path | None:
    import os
    root = os.environ.get("RIME_RENDERER_RULES")
    return Path(root) if root else None


@cache
def _engine_of(root: Path | None, extra: tuple) -> Engine:
    return Engine(build(root, extra=extra) if root else build(extra=extra))


def engine() -> Engine:
    """the engine of the rule book in frontend/renderer/rules, or of another rules root (``RIME_RENDERER_RULES``: the
    questionnaire builder's variant roots, where a generated language replaces a hand-written one); inside
    ``reading(pair)`` of a language the root has a folder for but index.star does not register (Bhojpuri), the book
    with that language added"""
    code = _LANG.get()
    return _engine_of(_root(), (code,) if code else ())


engine.cache_clear = _engine_of.cache_clear


def unregistered(pair: str | None) -> str | None:
    """the pair's language when the rules root has its folder but index.star does not register it, else None"""
    code = (pair or "").split("-")[0]
    if not code or code in _engine_of(_root(), ()).languages:
        return None
    from frontend.renderer.book import RENDERER_RULES
    return code if ((_root() or RENDERER_RULES) / code / "language.star").exists() else None


@contextlib.contextmanager
def reading(pair: str | None):
    """read a reply of ``pair`` inside this: a registered pair (hi-en, ta-en ...) changes nothing; an unregistered
    language's reply (bho-en) is read with the book that adds it, so Hindi and Tamil never see its lexicons"""
    code = unregistered(pair)
    token = _LANG.set(code) if code else None
    try:
        yield
    finally:
        if token is not None:
            _LANG.reset(token)


__all__ = ["Context", "Engine", "NoCase", "Reader", "RuleError", "engine", "fired", "reading", "unregistered"]
