"""The grammar engine: parse a written span with the class grammars of the book.

A grammar is a set of named nonterminals (``rule(name, body, ...)`` in ``rules/common/*.star``). A body is built from

    lit("/")        a literal (case-insensitive unless case=True)
    typed("int")    a typed terminal: one regex and a value (common/slots.star)
    lex("unit")     a lexicon: the longest surfaces first, each with its value (every language's rows, and data tables)
    ref("QUANTITY") another nonterminal
    seq(a, b, ...)  in order; between two items optional spaces by default, glued(x) for none, spaced(x) for some
    alt(a, b, ...)  alternatives, the first that leads to a whole parse wins
    opt(x)          zero or one
    many(x, ...)    one or more (value: the list of the parts)
    bind("q", x)    names a part's value for the production's ``when`` / ``value`` expressions

A space between two items may be left out, but never inside a word or a number: two letters of one script, or two digits,
never meet at an optional space (so ``k`` never matches the start of ``kg`` and ``20`` never matches half of ``2024``). A
glued item may split them (``2300`` = ``23`` + ``00`` in ``2300 hrs``).

Parsing is a backtracking search over the whole span, memoised per (nonterminal, position). Every full parse is returned,
in priority order: a nonterminal's productions in declaration order, alternatives left to right, longer lexicon surfaces
before shorter ones. The caller takes the first; the others are kept for the trace (an ambiguous span is visible).
"""
from __future__ import annotations

import re
from collections import ChainMap
from dataclasses import dataclass

from frontend.common.scripts import block_of
from frontend.renderer.expr import ExprError, compile_expr, run

_CAP = 64                 # results kept per (nonterminal, position): spans are short, this only bounds pathological rules
_RULE_ERRORS = (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, AttributeError, AssertionError)


class Env(ChainMap):
    """Names an expression sees; a missing name is None (an optional part that did not match)."""

    def __missing__(self, key):
        return None


@dataclass(frozen=True)
class Parse:
    value: object
    ids: tuple              # the productions behind the value, outermost last
    text: str


def char_class(c: str):
    """What a character is for the no-split rule: 'd' digit, 'L' Latin letter, the script block of an Indic letter or
    mark (any code point of the block, so a vowel sign continues its word), else None."""
    if c.isdigit() and c.isascii():
        return "d"
    if c.isascii():
        return "L" if c.isalpha() else None
    code = block_of(c)
    if code is not None:
        return {"hi": "deva", "ta": "taml", "te": "telu"}.get(code, code)      # one class per Indic script
    return "L" if c.isalpha() else None


def _joins_word(text: str, pos: int) -> bool:
    """True when ``pos`` is inside a word or a number (the characters on both sides are of one letter / digit class)."""
    if pos <= 0 or pos >= len(text):
        return False
    a, b = char_class(text[pos - 1]), char_class(text[pos])
    return a is not None and a == b


class Grammar:
    """The compiled grammar of a book: ``parse(root, text)`` -> every whole parse, best first."""

    def __init__(self, data: dict, lexicons: dict, functions: dict):
        self.functions = functions
        self.slots = {}
        for name, s in data["slots"].items():
            try:
                rx = re.compile(s["pattern"])
            except re.error as e:
                raise ExprError(f"slot {name}: bad regex: {e}") from None
            self.slots[name] = (rx, compile_expr(s["value"], f"slot {name}") if s.get("value") else None,
                                compile_expr(s["when"], f"slot {name}") if s.get("when") else None)
        self.lexicons = {}
        for name, (rows, stems) in lexicons.items():
            cs = name.endswith("_cs")
            table = {}
            for surface, value in rows.items():
                key = re.sub(r"\s+", " ", surface if cs else surface.lower())
                table.setdefault(key, value)
            lengths = sorted({len(k) for k in table}, reverse=True)
            self.lexicons[name] = (table, lengths, cs, sorted(stems.items(), key=lambda kv: -len(kv[0])))
        self.rules = {}
        for name, prods in data["rules"].items():
            self.rules[name] = [(p["id"], p["body"], compile_expr(p["when"], p["id"]) if p.get("when") else None,
                                 compile_expr(p["value"], p["id"]) if p.get("value") else None) for p in prods]

    # ------------------------------------------------------------------------------------------------------- entry
    def parse(self, root: str, text: str) -> list[Parse]:
        text = text.strip()
        if not text or root not in self.rules:
            return []
        state = _State(self, text)
        out = []
        for end, value, _, ids in state.ref(root, 0):
            if end == len(text):
                out.append(Parse(value, ids, text))
        return out

    def first(self, root: str, text: str):
        found = self.parse(root, text)
        return found[0] if found else None


class _State:
    """One parse of one text: the memo table and the node matchers. A match is (end, value, binds, ids)."""

    def __init__(self, g: Grammar, text: str):
        self.g, self.text, self.low = g, text, text.lower()
        self.memo: dict = {}

    # ---------------------------------------------------------------------------------------------- separators
    def _after_sep(self, pos: int, sep: str):
        t = self.text
        if sep == "":
            return [pos] if pos < len(t) and not t[pos].isspace() else ([pos] if pos == len(t) else [])
        q = pos
        while q < len(t) and t[q].isspace():
            q += 1
        if sep == " " and q == pos:
            return []
        if q == pos and _joins_word(t, pos):
            return []
        return [q]

    # -------------------------------------------------------------------------------------------------- nodes
    def node(self, n: dict, pos: int):
        t = n["t"]
        if t == "lit":
            s = n["s"]
            hay = self.text if n.get("case") else self.low
            key = s if n.get("case") else s.lower()
            return [(pos + len(s), self.text[pos:pos + len(s)], {}, ())] if hay.startswith(key, pos) else []
        if t == "slot":
            rx, value, when = self.g.slots[n["name"]]
            m = rx.match(self.text, pos)
            if not m or m.end() == pos:
                return []
            env = Env({"text": m.group(0), **{f"g{i}": v for i, v in enumerate(m.groups(), 1)}})
            try:
                if when is not None and not run(when, env, self.g.functions):
                    return []
                v = run(value, env, self.g.functions) if value is not None else m.group(0)
            except _RULE_ERRORS:
                return []
            return [(m.end(), v, {}, ())]
        if t == "lex":
            table, lengths, cs, stems = self.g.lexicons[n["name"]]
            hay = self.text if cs else self.low
            out = []
            for stem, v in stems:                  # a stem takes the rest of its word: ~நாள -> நாளுக்கு
                if hay.startswith(stem, pos):
                    e = pos + len(stem)
                    while e < len(hay) and char_class(hay[e]) == char_class(stem[-1]) is not None:
                        e += 1
                    lv = self._lexval(v, pos, e)
                    if isinstance(lv, dict) and e > pos + len(stem) and hay[pos:e] not in table:   # a case ending after the stem: kept for the reader
                        lv = {**lv, "stem": stem}
                    out.append((e, lv, {}, ()))
            for L in lengths:
                if pos + L <= len(hay):
                    v = table.get(hay[pos:pos + L])
                    if isinstance(v, dict) and v.get("upper_only") and not self.text[pos:pos + L].isupper():
                        continue                   # TRY is a currency, try a word
                    if v is not None:
                        out.append((pos + L, self._lexval(v, pos, pos + L), {}, ()))
            out.sort(key=lambda r: -r[0])
            return out
        if t == "ref":
            return [(e, v, {}, ids) for e, v, _, ids in self.ref(n["name"], pos)]
        if t == "bind":
            return [(e, v, {**b, n["name"]: v}, ids) for e, v, b, ids in self.node(n["x"], pos)]
        if t == "opt":
            return self.node(n["x"], pos) + [(pos, None, {}, ())]
        if t == "alt":
            out = []
            for x in n["items"]:
                out += self.node(x, pos)
            return out
        if t == "seq":
            return self._seq(n["items"], pos)
        if t == "sep":                             # glued(x) outside a sequence: nothing before it to touch
            return self.node(n["x"], pos)
        if t == "rep":
            return self._rep(n, pos)
        raise ValueError(f"unknown grammar node {t!r}")

    def _lexval(self, v, a, b):
        return {**v, "written": self.text[a:b]} if isinstance(v, dict) else v

    def _seq(self, items, pos):
        partial = [(pos, None, {}, ())]
        for k, it in enumerate(items):
            nxt = []
            x = it["x"]
            for p, _, b, ids in partial:
                if x["t"] == "opt":                    # an optional item left out takes no separator either
                    nxt.append((p, None, b, ids))
                    x_in = x["x"]
                else:
                    x_in = x
                starts = [p] if k == 0 else self._after_sep(p, it["sep"])
                for q in starts:
                    for e, v, b2, ids2 in self.node(x_in, q):
                        nxt.append((e, v, {**b, **b2}, ids + ids2))
                        if len(nxt) > _CAP * 4:
                            break
            partial = nxt
            if not partial:
                return []
        return [(e, None, b, ids) for e, _, b, ids in partial]

    def _rep(self, n, pos):
        out = []
        frontier = [(pos, [], {}, ())]
        for k in range(n["max"]):
            nxt = []
            for p, vals, b, ids in frontier:
                starts = [p]
                if k:
                    starts = []
                    tight = n["sep"] == "" and n.get("between")          # the between part holds its own spaces
                    for q in ([p] if tight else self._after_sep(p, n["sep"])):
                        if n.get("between"):
                            for e, _, _, _ in self.node(n["between"], q):
                                starts += [e] if tight else self._after_sep(e, n["sep"])
                        else:
                            starts.append(q)
                for q in starts:
                    for e, v, b2, ids2 in self.node(n["x"], q):
                        if e > p:
                            nxt.append((e, vals + [v], {**b, **b2}, ids + ids2))
            frontier = nxt[:_CAP]
            if not frontier:
                break
            if k + 1 >= n["min"]:
                out += frontier
        out.sort(key=lambda r: -len(r[1]))         # more repetitions first (the whole span is what we want)
        return out

    # ---------------------------------------------------------------------------------------------- nonterminals
    def ref(self, name: str, pos: int):
        key = (name, pos)
        if key in self.memo:
            return self.memo[key]
        self.memo[key] = []                        # a left-recursive rule fails instead of looping
        out = []
        for rid, body, when, value in self.g.rules[name]:
            for e, v, b, ids in self.node(body, pos):
                env = Env(b, {"text": self.text[pos:e]})
                try:
                    if when is not None and not run(when, env, self.g.functions):
                        continue
                    val = run(value, env, self.g.functions) if value is not None else (next(iter(b.values())) if len(b) == 1 else
                                                                      (v if v is not None else self.text[pos:e]))
                except _RULE_ERRORS:
                    continue
                if val is None:
                    continue
                out.append((e, val, {}, ids + (rid,)))
                if len(out) >= _CAP:
                    break
        self.memo[key] = out
        return out

