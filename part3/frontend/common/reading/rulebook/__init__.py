"""The rulebook: every language and class rule of the regex renderer, loaded from ``frontend/common/reading/rules/``.

    from frontend.common.reading.rulebook import rulebook
    rb = rulebook()                          # loaded and compiled once per process
    rb.reader("hi", "amount")(spec)          # a reader of one language: spec -> words
    rb.parse_rules("DATE", "pre")            # the ordered parse rules of a reader kind and stage
    rb.trace()                               # context manager: the ids of every rule that fired inside it

The engine (``parse.py``, ``readings.py``; the regex ``route.py`` / ``render.py`` until 2026-11-29) calls these and holds no language or class rule of
its own. The format of the rule files: ``frontend/common/reading/rules/README.md``.
"""
from __future__ import annotations

import contextlib
import contextvars
import importlib
import re
from collections import ChainMap
from functools import lru_cache
from types import SimpleNamespace

from frontend.common.reading.rulebook.expr import (
    ExprError,
    compile_expr,
    compile_template,
    run,
)
from frontend.common.reading.rulebook.loader import RuleError, build

_TRACE: contextvars.ContextVar[list | None] = contextvars.ContextVar("rulebook_trace", default=None)


class Env(ChainMap):
    """Names an expression sees: let names, then functions, then the value's fields. A missing name is None. A field that
    shares a function's name (``year``) is read as ``spec["year"]``."""

    def __missing__(self, key):
        return None


class NoCase(ValueError):
    """No case of a reader matched its input."""


def resolve(ref: str):
    """'package.module:function' -> the function."""
    mod, _, name = ref.partition(":")
    fn = getattr(importlib.import_module(mod), name, None)
    if not callable(fn):
        raise RuleError(f"resolver {ref!r} is not a function")
    return fn


def fired(rule_id: str):
    """Record that a rule produced a result (inside ``Rulebook.trace``)."""
    out = _TRACE.get()
    if out is not None:
        out.append(rule_id)


def _public_functions(module_name: str) -> dict:
    mod = importlib.import_module(module_name)
    return {k: v for k, v in vars(mod).items() if callable(v) and not k.startswith("_") and not isinstance(v, type)}


# functions every expression can call, whatever the language
def _join(parts, sep=" "):
    return sep.join(p for p in parts if p)


def _fail(message):
    raise AssertionError(message)


GENERIC = {"int": int, "float": float, "str": str, "len": len, "abs": abs, "round": round, "min": min, "max": max, "list": list, "dict": dict,
               "tuple": tuple, "bool": bool, "sorted": sorted, "divmod": divmod, "is_int": lambda x: float(x).is_integer(), "join": _join,
               "pieces": lambda pattern, s: [x for x in re.split(pattern, s) if x],      # the non-empty parts between separators
               "lengths": lambda parts: [len(x) for x in parts],
               "merge": lambda a, b: {**a, **b}, "without": lambda d, *keys: {k: v for k, v in d.items() if k not in keys},
               "fail": _fail, "re_sub": re.sub, "matches": lambda p, s: re.search(p, s) is not None, "fullmatch": lambda p, s: re.fullmatch(p, s) is not None}


class Reader:
    """A compiled reader: ordered cases (``when`` / ``let`` / ``say`` or ``value``) or a Python resolver."""

    def __init__(self, data: dict, functions: dict):
        self.id, self.args, self.otherwise = data["id"], data["args"], data["otherwise"]
        self.functions = functions
        self.fn = resolve(data["resolver"]) if data.get("resolver") else None
        self.cases = []
        for c in data["cases"]:
            where = c["id"]
            try:
                self.cases.append((
                    c["id"],
                    compile_expr(c["when"], where) if c.get("when") else None,
                    [(name, compile_expr(src, where)) for name, src in c.get("let") or []],
                    compile_template(c["say"], where) if c.get("say") is not None else compile_expr(c["value"], where),
                ))
            except ExprError as e:
                raise RuleError(str(e)) from None

    def __call__(self, *args, **kwargs):
        if self.fn is not None:
            out = self.fn(*args, **kwargs)
            fired(self.id)
            return out
        inputs = dict(zip(self.args, args), **kwargs)
        fields = dict(inputs["spec"], **inputs) if "spec" in inputs else inputs     # a spec's fields are names too
        lets: dict = {}
        env = Env(lets, self.functions, fields)
        for cid, when, let, out in self.cases:
            if when is not None and not run(when, env):
                continue
            for name, code in let:
                lets[name] = run(code, env)
            result = run(out, env)
            fired(cid)
            return result
        if self.otherwise == "none":
            return None
        raise NoCase(f"{self.id}: no case matches {inputs}")


class ParseRule:
    """A compiled parse rule: a regex with conditions and a value, or a Python resolver.

    For a ``match=`` rule, on the text the rule asks for (``on=``): no full match -> next rule; ``when`` false -> next rule;
    then the ``let`` names; ``check`` false -> STOP (the stage gives None, as a parser that refuses the shape); ``value`` None ->
    next rule, else the value is the spec. ``__call__(text)`` returns a spec, None or STOP."""
    STOP = object()

    def __init__(self, data: dict, functions: dict, transforms: dict, macros):
        self.id = data["id"]
        self.lang = data.get("lang")
        self.fn = resolve(data["resolver"]) if data.get("resolver") else None
        self.functions = functions
        if self.fn is None:
            flags = 0
            for f in data.get("flags") or "":
                flags |= {"I": re.IGNORECASE, "S": re.DOTALL, "M": re.MULTILINE, "X": re.VERBOSE}[f]
            try:
                self.rx = re.compile(macros(data["match"]), flags)
            except re.error as e:
                raise RuleError(f"{self.id}: bad regex: {e}") from None
            if data["on"] not in transforms:
                raise RuleError(f"{self.id}: on={data['on']!r} is not one of {sorted(transforms)}")
            self.on = transforms[data["on"]]
            try:
                self.when = compile_expr(data["when"], self.id) if data.get("when") else None
                self.let = [(name, compile_expr(src, self.id)) for name, src in data.get("let") or []]
                self.check = compile_expr(data["check"], self.id) if data.get("check") else None
                self.value = compile_expr(data["value"], self.id)
            except ExprError as e:
                raise RuleError(str(e)) from None

    def __call__(self, text: str):
        if self.fn is not None:
            out = self.fn(text)
            if out is not None:
                fired(self.id)
            return out
        t = self.on(text)
        m = self.rx.fullmatch(t)
        if not m:
            return None
        fields = {f"g{i}": g for i, g in enumerate(m.groups(), 1)}
        fields.update({f"s{i}": m.start(i) for i in range(1, len(m.groups()) + 1)})       # where group i starts / ends
        fields.update({f"e{i}": m.end(i) for i in range(1, len(m.groups()) + 1)})
        fields.update(m.groupdict())
        fields.update(text=t, raw=text)
        lets: dict = {}
        env = Env(lets, self.functions, fields)
        if self.when is not None and not run(self.when, env):
            return None
        for name, code in self.let:
            lets[name] = run(code, env)
        if self.check is not None and not run(self.check, env):
            return self.STOP
        out = run(self.value, env)
        if out is None:
            return None
        if out is self.STOP:
            return self.STOP
        fired(self.id)
        return out


class Rulebook:
    def __init__(self, data: dict):
        self.data = data
        self.order = data["order"]
        self.languages = {L["code"]: L for L in data["languages"]}
        self._functions = {code: self._language_functions(L) for code, L in self.languages.items()}
        self._readers = {code: {name: Reader(r, self._functions[code]) for name, r in L["readers"].items()}
                         for code, L in self.languages.items()}
        self._hooks = {code: {name: resolve(ref) for name, ref in L["hooks"].items()} for code, L in self.languages.items()}
        self._parse = None                       # compiled on first use (parse rules need the engine's text transforms)

    # ------------------------------------------------------------------------------------------- language side
    def _language_functions(self, L: dict) -> dict:
        from frontend.common.reading.rulebook import helpers
        fns = {}
        if L.get("numerals"):
            fns.update(_public_functions(L["numerals"]))
        fns.update(helpers.for_language(L["code"]))
        for module in L.get("functions", []):
            fns.update(_public_functions(module))
        fns.update(GENERIC)                      # the generic names win over a same-named numeral helper (tamil.join)
        code = L["code"]
        fns["use"] = lambda name, *a, **k: self.reader(code, name)(*a, **k)          # another reader of this language
        fns["reader_of"] = lambda lang, name: self.reader(lang, name)                  # a reader of another language
        return fns

    def reader(self, lang: str, name: str) -> Reader:
        return self._readers[lang][name]

    def readers(self, lang: str) -> SimpleNamespace:
        return SimpleNamespace(**self._readers[lang])

    def hooks(self, lang: str) -> SimpleNamespace:
        return SimpleNamespace(**self._hooks[lang]) if self._hooks[lang] else None

    def numerals(self, lang: str):
        return importlib.import_module(self.languages[lang]["numerals"])

    def cues(self, lang: str) -> dict:
        return {k: tuple(v) for k, v in self.languages[lang]["cues"].items()}

    # ---------------------------------------------------------------------------------------------- parse side
    def parse_rules(self, kind: str, stage: str) -> list[ParseRule]:
        if self._parse is None:
            from frontend.common.reading.rulebook import helpers
            fns = dict(helpers.for_parsing(), **GENERIC)
            fns["STOP"] = ParseRule.STOP
            transforms, macros = helpers.transforms(), helpers.expand_macros
            self._parse = {k: {s: [ParseRule(r, fns, transforms, macros) for r in rules] for s, rules in stages.items()}
                           for k, stages in self.data["parse"].items()}
        return self._parse.get(kind, {}).get(stage, [])

    def run_stage(self, kind: str, stage: str, text: str):
        """The first spec the stage's rules give for ``text``, or None (also when a rule stops the stage)."""
        for rule in self.parse_rules(kind, stage):
            out = rule(text)
            if out is ParseRule.STOP:
                return None
            if out is not None:
                return out
        return None

    # ----------------------------------------------------------------------------------------------- provenance
    @staticmethod
    @contextlib.contextmanager
    def trace():
        """Collect the ids of the rules that fire inside the block: ``with rb.trace() as ids: ...``."""
        ids: list = []
        token = _TRACE.set(ids)
        try:
            yield ids
        finally:
            _TRACE.reset(token)


@lru_cache(maxsize=1)
def rulebook() -> Rulebook:
    return Rulebook(build())


__all__ = ["NoCase", "ParseRule", "Reader", "RuleError", "Rulebook", "fired", "resolve", "rulebook"]
