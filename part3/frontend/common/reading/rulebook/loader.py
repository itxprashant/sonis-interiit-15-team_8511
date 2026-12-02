"""Evaluate the rule files (``frontend/common/reading/rules/``, Starlark) into one plain-data rulebook.

The rule files declare; this module collects. Each file is evaluated on its own with the declaring functions below
(``language``, ``cue``, ``reader``, ``parse_rule`` ...) in scope, plus ``case`` / ``when`` helpers that build plain
dicts. Starlark gives loops, functions and ``load()`` of shared helper files, and nothing else: no I/O, no clock, no
randomness, so the same files always give the same rulebook.

The result is JSON-able data (expressions stay source strings; Python resolvers stay ``"module:function"`` names). It is
cached under ``outputs/rulebook/`` by a hash of every rule file, so a machine without the ``starlark-pyo3`` package can
still load a rulebook built elsewhere.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from shared.paths import READING_RULES, outputs_for

FORMAT_VERSION = 2
CACHE = outputs_for("rulebook")

# the v5 classes a rule file may be named after (docs/components/tags_v5.md), plus the per-language identity file
CLASSES = ("MONEY", "MEASURE", "DATETIME", "CARDINAL", "ORDINAL", "FRACTION", "RANGE", "SCORE", "PHONE", "EMAIL", "ID",
           "LETTERS", "TITLE", "SHORT", "NAME", "PLAIN")
STAGES = ("pre", "strict", "more")        # the stages parse_fact runs, in this order; other stage names are sub-chains
KINDS = ("AMT", "TIME", "DATE", "NUM", "PCT", "ID", "UPI")
LANGUAGE_KEYS = {"name", "script", "digit_zero", "full_stop", "untagged_fact_lang", "translit_before_routing",
                 "other_native_as_english", "reads_codes", "glues_case_endings", "keeps_written_currency", "words"}


class RuleError(ValueError):
    pass


def _sources(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix in (".star", ".py") and "__pycache__" not in p.parts)


def source_hash(root: Path = READING_RULES) -> str:
    h = hashlib.sha1(f"format {FORMAT_VERSION}".encode())
    for p in _sources(root):
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------------ evaluation
class _Book:
    """What the declaring functions write into, file by file."""

    def __init__(self):
        self.order: list[str] = []
        self.languages: dict[str, dict] = {}
        self.parse: dict[str, dict[str, list]] = {k: {s: [] for s in STAGES} for k in KINDS}
        self.common_functions: list[str] = []
        self.ids: dict[str, str] = {}

    def lang(self, code):
        return self.languages.setdefault(code, {"code": code, "cues": {}, "readers": {}, "hooks": {}, "functions": []})

    def claim(self, rid, where):
        if rid in self.ids:
            raise RuleError(f"{where}: rule id {rid!r} is already used in {self.ids[rid]}")
        self.ids[rid] = where


def _builders(book: _Book, scope: str, cls: str | None, where: str):
    """The functions a rule file can call. ``scope`` is the language code of the file's folder, or "common"."""

    def need_lang(fn):
        if scope == "common":
            raise RuleError(f"{where}: {fn}() belongs in a language folder, not common/")
        return book.lang(scope)

    def languages(*codes):
        if where != "index.star":
            raise RuleError(f"{where}: languages() belongs in index.star")
        book.order = list(codes)

    def language(**kw):
        L = need_lang("language")
        bad = set(kw) - LANGUAGE_KEYS
        if bad:
            raise RuleError(f"{where}: unknown language() fields {sorted(bad)}")
        L.update(kw)

    def numerals(module):
        need_lang("numerals")["numerals"] = module

    def functions(module):
        need_lang("functions")["functions"].append(module)

    def cue(key, words):
        L = need_lang("cue")
        L["cues"].setdefault(key, []).extend(words)

    def reader(name, cases=None, resolver=None, args=None, otherwise="fail"):
        L = need_lang("reader")
        if (cases is None) == (resolver is None):
            raise RuleError(f"{where}: reader {name!r} needs exactly one of cases= or resolver=")
        if name in L["readers"]:
            raise RuleError(f"{where}: reader {name!r} is declared twice for {scope}")
        rid = f"{scope}.{cls or 'language'}.{name}"
        book.claim(rid, where)
        cs = []
        for k, c in enumerate(cases or []):
            c = dict(c)
            c.setdefault("id", f"{rid}#{k + 1}")
            book.claim(c["id"], where)
            cs.append(c)
        L["readers"][name] = {"id": rid, "class": cls, "cases": cs, "resolver": resolver, "args": args or ["spec"],
                              "otherwise": otherwise}

    def hook(name, resolver):
        need_lang("hook")["hooks"][name] = resolver

    def parse_rule(kind, stage, id, match=None, flags="", on="text", when=None, let=None, check=None, value=None,
                   resolver=None, order=None, examples=None):
        if kind not in KINDS:
            raise RuleError(f"{where}: parse_rule {id!r}: kind must be one of {KINDS}")
        if (match is None) == (resolver is None):
            raise RuleError(f"{where}: parse_rule {id!r} needs exactly one of match= or resolver=")
        if match is not None and value is None:
            raise RuleError(f"{where}: parse_rule {id!r}: a match= rule needs value=")
        book.claim(id, where)
        rules = book.parse[kind].setdefault(stage, [])
        rules.append({"id": id, "lang": None if scope == "common" else scope, "class": cls, "match": match, "flags": flags,
                      "on": on, "when": when, "let": [[k, v] for k, v in (let or {}).items()], "check": check,
                      "value": value, "resolver": resolver, "order": len(rules) * 10 if order is None else order,
                      "examples": examples or []})

    def case(when=None, let=None, say=None, value=None, id=None, examples=None):
        if (say is None) == (value is None):
            raise RuleError(f"{where}: case() needs exactly one of say= or value=")
        out = {"when": when, "let": [[k, v] for k, v in (let or {}).items()] if isinstance(let, dict) else (let or []),
               "say": say, "value": value, "examples": list(examples or [])}
        if id is not None:
            out["id"] = id
        return out

    def example(written=None, says=None, kind=None, args=None, source=None):
        """A reading example: the written form (parsed as ``kind``, or the reader's own kind) or the reader's ``args``, and
        the words the whole reading must give. ``source`` names where it comes from (a bank entry id)."""
        if says is None or (written is None) == (args is None):
            raise RuleError(f"{where}: example() needs says= and exactly one of written= or args=")
        return {"written": written, "kind": kind, "args": args, "says": says, "source": source}

    return {"languages": languages, "language": language, "numerals": numerals, "functions": functions, "cue": cue, "reader": reader,
                "hook": hook, "parse_rule": parse_rule, "case": case, "example": example}


def _evaluate(root: Path) -> dict:
    import starlark as sl  # only needed to build; a cached rulebook loads without it

    glb = sl.Globals.standard()
    dialect = sl.Dialect.extended()
    book = _Book()

    def load_file(name):                      # load("//lib/slots.star", "SLOT"): shared helper files, no declarations
        path = root / name.lstrip("/")
        m = sl.Module()
        sl.eval(m, sl.parse(str(path.relative_to(root)), path.read_text(encoding="utf-8"), dialect), glb, sl.FileLoader(load_file))
        return m.freeze()

    def run(path: Path, scope: str, cls: str | None):
        where = str(path.relative_to(root))
        m = sl.Module()
        for name, fn in _builders(book, scope, cls, where).items():
            m.add_callable(name, fn)
        try:
            sl.eval(m, sl.parse(where, path.read_text(encoding="utf-8"), dialect), glb, sl.FileLoader(load_file))
        except sl.StarlarkError as e:
            raise RuleError(f"{where}: {e}") from None

    run(root / "index.star", "common", None)
    for path in sorted((root / "common").glob("*.star")):
        run(path, "common", _class_of(path))
    for code in book.order:
        folder = root / code
        if not (folder / "language.star").exists():
            raise RuleError(f"{code}/language.star is missing (every language in index.star needs one)")
        run(folder / "language.star", code, None)
        for path in sorted(folder.glob("*.star")):
            if path.name != "language.star":
                run(path, code, _class_of(path))
    for kind in book.parse.values():
        for rules in kind.values():
            rules.sort(key=lambda r: r["order"])     # stable: file order within one order number
    return {"format": FORMAT_VERSION, "order": book.order, "languages": [book.languages[c] for c in book.order],
            "parse": book.parse}


def _class_of(path: Path) -> str:
    if path.stem not in CLASSES:
        raise RuleError(f"{path.name}: a rule file is named after a v5 class ({', '.join(CLASSES)}) or is language.star")
    return path.stem


def build(root: Path = READING_RULES, use_cache: bool = True) -> dict:
    """The rulebook as plain data: from the cache when the rule files are unchanged, else by evaluating them."""
    key = source_hash(root)
    cached = CACHE / f"rulebook_{key}.json"
    if use_cache and cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    data = _evaluate(root)
    data["source_hash"] = key
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        tmp.replace(cached)
    except OSError:
        pass
    return data
