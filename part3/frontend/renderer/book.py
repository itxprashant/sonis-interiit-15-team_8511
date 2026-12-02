"""Load the rule files (``frontend/renderer/rules/``, Starlark) into one plain-data book.

The rule files declare; this module collects. Each file runs with the declaring functions below in scope. Starlark gives
loops, functions and ``load()`` and nothing else (no I/O, no clock, no randomness), so the same files always give the same
book. The result is JSON-able (expressions stay source strings, Python code stays ``"module:function"`` names) and is
cached under ``outputs/renderer_book/`` by a hash of the rule files, so a machine without ``starlark-pyo3`` can load a book
built elsewhere.

What a book holds (the format is ``rules/README.md``):

    slots       typed terminals of the grammar (digits, int, decimal ...): a regex and a value expression
    rules       nonterminal -> its productions in priority order: a body (grammar nodes), when, value, id, examples
    lexicons    name -> surface -> value, from every language's lexicon(...) lines and from frontend/data tables
    classes     tagger leaf -> how a span of it is read: the grammar root and the fallback chain
    untagged    the order in which class grammars try a plain word that carries digits
    languages   code -> identity, policies, spoken terms, tables, numerals module, readers, output hooks

A lexicon also records where each row came from (``by_lang``: surface -> the languages that declare it; ``stems_by_lang``
the same for stems), so the planner and the text code can ask "is this a cue word of Hindi or Tamil" (engine.Engine.cue).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from shared.paths import RENDERER_RULES, outputs_for

FORMAT_VERSION = 3                 # 3: lexicons carry by_lang / stems_by_lang, languages carry tables
CACHE = outputs_for("renderer_book")

# The tagger's v16 leaves (docs/components/tags_v5.md): a class file is named after one of them.
LEAVES = ("MONEY", "MEASURE", "DATETIME", "RANGE", "SCORE", "CARDINAL", "ORDINAL", "FRACTION", "PHONE", "EMAIL", "ID",
          "LETTERS", "TITLE", "SHORT", "NAME", "PLAIN")
# Links a class's fallback chain may name, in the order a span meets them (fallback.py).
CHAIN_LINKS = ("grammar", "resolver", "trim", "parts", "source_reader", "llm", "baseline")
LANGUAGE_KEYS = {"name", "script", "digit_zero", "full_stop", "terms", "symbols", "untagged_fact_lang", "other_native_as_english",
                 "reads_codes", "units_as_written", "units_said", "words_said",
                 "translit", "sentence_marks", "letter_names", "duration_style"}
# What a policy is when a language does not declare it (engine.Engine.policy). ``sentence_marks`` defaults to full_stop + ".".
POLICY_DEFAULTS = {"translit": False, "duration_style": "measure", "letter_names": {}}
DURATION_STYLES = ("measure", "time")
SEPS = ("~", "", " ")


class RuleError(ValueError):
    pass


def _sources(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix in (".star", ".py") and "__pycache__" not in p.parts)


def source_hash(root: Path = RENDERER_RULES) -> str:
    h = hashlib.sha1(f"format {FORMAT_VERSION}".encode())
    for p in _sources(root):
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------------------- grammar node builders
def _node(x):
    """A grammar item: a node dict, or a plain string (a literal)."""
    if isinstance(x, str):
        return {"t": "lit", "s": x}
    if isinstance(x, dict) and "t" in x:
        return x
    raise RuleError(f"not a grammar node: {x!r}")


def _grammar_builders():
    def lift(x):
        """glued(x) / spaced(x), also under opt() or bind(): the separator belongs to the sequence item."""
        if x["t"] == "sep":
            return x["sep"], x["x"]
        if x["t"] in ("opt", "bind"):
            sep, inner = lift(x["x"])
            return sep, dict(x, x=inner)
        return "~", x

    def seq(*items):
        out = []
        for x in items:
            sep, inner = lift(_node(x))
            out.append({"sep": sep, "x": inner})
        if out:
            out[0]["sep"] = "~"
        return {"t": "seq", "items": out}

    def alt(*items):
        return {"t": "alt", "items": [_node(x) for x in items]}

    def opt(x):
        return {"t": "opt", "x": _node(x)}

    def many(x, min=1, max=8, sep="~", between=None):
        """``x`` repeated; ``between`` is a node matched between two repetitions (its value is dropped)."""
        if sep not in SEPS:
            raise RuleError(f"many(): sep must be one of {SEPS}")
        return {"t": "rep", "x": _node(x), "min": min, "max": max, "sep": sep,
                "between": _node(between) if between is not None else None}

    def ref(name):
        return {"t": "ref", "name": name}

    def lex(name):
        return {"t": "lex", "name": name}

    def slot(name):
        """A typed terminal declared with slot(...) in common/slots.star."""
        return {"t": "slot", "name": name}

    def lit(s, case=False):
        return {"t": "lit", "s": s, "case": case}

    def bind(name, x):
        return {"t": "bind", "name": name, "x": _node(x)}

    def glued(x):
        """No space before ``x``: it touches what comes before (5kg, ₹500, 2300 hrs)."""
        return {"t": "sep", "sep": "", "x": _node(x)}

    def spaced(x):
        """At least one space before ``x``."""
        return {"t": "sep", "sep": " ", "x": _node(x)}

    return {"seq": seq, "alt": alt, "opt": opt, "many": many, "ref": ref, "lex": lex, "typed": slot, "lit": lit, "bind": bind, "glued": glued,
                "spaced": spaced}


def _plain(value, where):
    """``value`` as plain JSON data (so a fresh book and one read back from the cache are the same): string keys only."""
    def walk(x):
        if isinstance(x, dict):
            if not all(isinstance(k, str) for k in x):
                raise RuleError(f"{where}: dict keys must be strings")
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [walk(v) for v in x]
        if x is None or isinstance(x, (str, int, float, bool)):
            return x
        raise RuleError(f"{where}: {type(x).__name__} is not plain data")
    return walk(value)


# ------------------------------------------------------------------------------------------------------ evaluation
class _Book:
    def __init__(self):
        self.order: list[str] = []
        self.languages: dict[str, dict] = {}
        self.slots: dict[str, dict] = {}
        self.rules: dict[str, list] = {}
        self.lexicons: dict[str, dict] = {}
        self.classes: dict[str, dict] = {}
        self.untagged: list[dict] = []
        self.examples: list[dict] = []
        self.ids: dict[str, str] = {}

    def lang(self, code):
        return self.languages.setdefault(code, {"code": code, "readers": {}, "hooks": {}, "functions": [], "terms": {},
                                                "tables": {}})

    def claim(self, rid, where):
        if rid in self.ids:
            raise RuleError(f"{where}: id {rid!r} is already used in {self.ids[rid]}")
        self.ids[rid] = where


def _builders(book: _Book, scope: str, stem: str, where: str):
    """The functions a rule file can call. ``scope`` is the language code of the file's folder, or "common"."""

    def need_lang(fn):
        if scope == "common":
            raise RuleError(f"{where}: {fn}() belongs in a language folder, not common/")
        return book.lang(scope)

    def need_common(fn):
        if scope != "common":
            raise RuleError(f"{where}: {fn}() belongs in common/ (a language supplies lexicons and readers only)")

    def languages(*codes):
        if where != "index.star":
            raise RuleError(f"{where}: languages() belongs in index.star")
        book.order = list(codes)

    def language(**kw):
        L = need_lang("language")
        bad = set(kw) - LANGUAGE_KEYS
        if bad:
            raise RuleError(f"{where}: unknown language() fields {sorted(bad)}")
        terms = kw.pop("terms", {})
        if "duration_style" in kw and kw["duration_style"] not in DURATION_STYLES:
            raise RuleError(f"{where}: duration_style must be one of {DURATION_STYLES}")
        if "letter_names" in kw:                                   # a dict A..Z -> the word a speaker says for the letter
            names = kw["letter_names"]
            if not isinstance(names, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in names.items()):
                raise RuleError(f"{where}: letter_names must be a dict of letter -> word")
            kw["letter_names"] = dict(names)
        if "words_said" in kw:                                     # a written Latin word -> how this language's spans say it
            said = kw["words_said"]
            if not isinstance(said, dict) or not all(isinstance(k, str) and re.fullmatch(r"[a-z]+", k) and isinstance(v, str) and v
                                                     for k, v in said.items()):
                raise RuleError(f"{where}: words_said must be a dict of lower-case Latin word -> said form")
            kw["words_said"] = dict(said)
        if "sentence_marks" in kw and not isinstance(kw["sentence_marks"], str):
            raise RuleError(f"{where}: sentence_marks must be a string of the marks that end a sentence")
        L.update(kw)
        L["terms"].update(terms)

    def numerals(module):
        need_lang("numerals")["numerals"] = module

    def functions(module):
        need_lang("functions")["functions"].append(module)

    def table(name, value):
        """Data of this language that is neither a surface lexicon nor a reader (part-of-day words, ending tables ...): a
        JSON-like value (dicts with string keys, lists, strings, numbers, booleans, None). Readers call ``table(name)`` or
        ``table_get(name, key, default)``; Python reads ``Engine.table(code, name)``. Declared once per language."""
        L = need_lang("table")
        if name in L["tables"]:
            raise RuleError(f"{where}: table {name!r} is declared twice for {scope}")
        L["tables"][name] = _plain(value, f"{where}: table {name!r}")

    def hook(name, resolver):
        if name not in ("tidy",):
            raise RuleError(f"{where}: unknown hook {name!r} (hooks: tidy)")
        need_lang("hook")["hooks"][name] = resolver

    # --- written side (common)
    def slot(name, pattern, value=None, when=None, case=False):
        need_common("slot")
        if name in book.slots:
            raise RuleError(f"{where}: slot {name!r} declared twice")
        book.slots[name] = {"pattern": pattern, "value": value, "when": when, "case": case, "where": where}

    def rule(name, body, value=None, when=None, id=None, examples=None, answers=None, declines=None):
        """A production of nonterminal ``name``. ``answers`` / ``declines``: ids of the questionnaire answers it is built
        from / must refuse (docs/plans/questionnaire_renderer.md §7.4, the dependency map)."""
        need_common("rule")
        prods = book.rules.setdefault(name, [])
        rid = id or f"{name}#{len(prods) + 1}"
        if "." not in rid:
            rid = f"{name}.{rid}"
        book.claim(rid, where)
        for ex in examples or []:
            book.examples.append(dict(ex, rule=rid))
        prods.append({"id": rid, "body": _node(body), "value": value, "when": when, "file": where,
                      "answers": list(answers or []), "declines": list(declines or [])})

    def table_lexicon(name, source):
        """A lexicon filled from a frontend/data table by a named provider (lexicons.py)."""
        need_common("table_lexicon")
        book.lexicons.setdefault(name, {"rows": {}, "tables": []})["tables"].append(source)

    def klass(leaf, root=None, chain=None, lang=None, absorb=None, free_attrs=None):
        """How a span of tagger leaf ``leaf`` is read: ``root`` (the grammar nonterminal; default: the leaf's name),
        ``chain`` (the fallback links tried in order), ``lang`` (a fixed reading language, e.g. "en" for codes),
        ``absorb`` (lexicons: a plain word right after the span that is one of their words belongs to the span, as the
        tagger left a clock word or a date noun out: 9:30 | மணிக்கு), ``free_attrs`` (context values of the tagger for which the
        fixed ``lang`` does not hold: the span is read in the tagger's own reading language, ID.address in Hindi)."""
        need_common("klass")
        if leaf not in LEAVES:
            raise RuleError(f"{where}: klass({leaf!r}): not a v16 leaf ({', '.join(LEAVES)})")
        chain = list(chain or ["grammar", "llm", "baseline"])
        bad = [c for c in chain if c.split(":")[0] not in CHAIN_LINKS]
        if bad:
            raise RuleError(f"{where}: klass({leaf!r}): unknown chain links {bad} (links: {CHAIN_LINKS})")
        book.classes[leaf] = {"leaf": leaf, "root": root or leaf, "chain": chain, "lang": lang, "file": where,
                              "absorb": list(absorb or []), "free_attrs": list(free_attrs or [])}

    def untagged(leaf, root=None, when=None, words=1):
        """A plain word with digits is tried as ``leaf`` (in declaration order) with grammar ``root`` (default: the
        class's); ``words``: how many following plain words the fact may take in (3 km, 5 lakh); ``when``: a condition
        on ``core``, the plain word. A plain word without digits is never read as a class: the tagger said it is a word."""
        need_common("untagged")
        book.untagged.append({"leaf": leaf, "root": root, "when": when, "words": words})

    def example(written, leaf, says=None, value=None, attr=None, before="", after="", source=None):
        """A written form of class ``leaf`` and what it must give: ``says`` {lang: words} and / or the parsed ``value``.
        ``before`` / ``after``: the words around it (context readers look at them); ``source``: a bank entry id."""
        if says is None and value is None:
            raise RuleError(f"{where}: example({written!r}) needs says= or value=")
        return {"written": written, "leaf": leaf, "says": says or {}, "value": value, "attr": attr, "before": before,
                "after": after, "source": source, "file": where, "rule": None}

    def examples(*exs):
        """Examples that belong to no single production (readers, whole classes): registered as tests."""
        for ex in exs:
            book.examples.append(ex)

    # --- language side
    def lexicon(name, rows):
        """Written surfaces of this language for lexicon ``name``: a list (the value is the surface) or a dict
        surface -> value. Every language's rows are merged, in registry order. In common/ only symbols belong here
        (₹ % ~ -), never a word of a language."""
        lx = book.lexicons.setdefault(name, {"rows": {}, "tables": []})
        items = rows.items() if isinstance(rows, dict) else [(r, {"word": r}) for r in rows]
        by = lx.setdefault("by_lang", {})
        for surface, value in items:
            lx["rows"].setdefault(surface, value)
            if scope != "common" and scope not in by.setdefault(surface, []):
                by[surface].append(scope)

    def lexicon_stems(name, stems):
        """Stems of this language for lexicon ``name`` that take the rest of their word (case endings kept: the stem
        மணி matches மணிக்கு): dict stem -> value."""
        need_lang("lexicon_stems")
        lx = book.lexicons.setdefault(name, {"rows": {}, "tables": []})
        lx.setdefault("stems", {}).update(stems)
        by = lx.setdefault("stems_by_lang", {})
        for stem_key in stems:
            if scope not in by.setdefault(stem_key, []):
                by[stem_key].append(scope)

    def reader(name, cases=None, resolver=None, args=None, otherwise="fail"):
        L = need_lang("reader")
        if (cases is None) == (resolver is None):
            raise RuleError(f"{where}: reader {name!r} needs exactly one of cases= or resolver=")
        if name in L["readers"]:
            raise RuleError(f"{where}: reader {name!r} is declared twice for {scope}")
        rid = f"{scope}.{name}"
        book.claim(rid, where)
        cs = []
        for k, c in enumerate(cases or []):
            c = dict(c)
            c.setdefault("id", f"{rid}#{k + 1}")
            book.claim(c["id"], where)
            cs.append(c)
        L["readers"][name] = {"id": rid, "cases": cs, "resolver": resolver, "args": args or ["v"],
                              "otherwise": otherwise, "file": where}

    def case(when=None, let=None, say=None, value=None, id=None, answers=None):
        if (say is None) == (value is None):
            raise RuleError(f"{where}: case() needs exactly one of say= or value=")
        out = {"when": when, "let": [[k, v] for k, v in (let or {}).items()], "say": say, "value": value,
               "answers": list(answers or [])}
        if id is not None:
            out["id"] = id
        return out

    fns = {"languages": languages, "language": language, "numerals": numerals, "functions": functions, "table": table, "hook": hook, "slot": slot,
               "rule": rule, "table_lexicon": table_lexicon, "klass": klass, "untagged": untagged, "example": example, "examples": examples,
               "lexicon": lexicon, "lexicon_stems": lexicon_stems,
               "reader": reader, "case": case}
    fns.update(_grammar_builders())
    return fns


def _evaluate(root: Path, extra: tuple = ()) -> dict:
    import starlark as sl  # only needed to build; a cached book loads without it

    glb = sl.Globals.standard()
    dialect = sl.Dialect.extended()
    book = _Book()
    helpers = _grammar_builders()

    def load_file(name):                      # load("//lib/range.star", "range_of"): helper files, grammar builders only
        path = root / name.lstrip("/")
        m = sl.Module()
        for k, fn in helpers.items():
            m.add_callable(k, fn)
        sl.eval(m, sl.parse(str(path.relative_to(root)), path.read_text(encoding="utf-8"), dialect), glb,
                sl.FileLoader(load_file))
        return m.freeze()

    def run(path: Path, scope: str):
        where = str(path.relative_to(root))
        m = sl.Module()
        for name, fn in _builders(book, scope, path.stem, where).items():
            m.add_callable(name, fn)
        try:
            sl.eval(m, sl.parse(where, path.read_text(encoding="utf-8"), dialect), glb, sl.FileLoader(load_file))
        except sl.StarlarkError as e:
            raise RuleError(f"{where}: {e}") from None

    run(root / "index.star", "common")
    book.order += [c for c in extra if c not in book.order]       # a language read with this book, not in its registry
    for path in sorted((root / "common").glob("*.star")):
        run(path, "common")
    for code in book.order:
        folder = root / code
        if not (folder / "language.star").exists():
            raise RuleError(f"{code}/language.star is missing (every language in index.star needs one)")
        run(folder / "language.star", code)
        for path in sorted(folder.glob("*.star")):
            if path.name != "language.star":
                run(path, code)
    _check(book)
    return {"format": FORMAT_VERSION, "order": book.order, "languages": [book.languages[c] for c in book.order],
            "slots": book.slots, "rules": book.rules, "lexicons": book.lexicons, "classes": book.classes,
            "untagged": book.untagged, "examples": book.examples}


def _refs(node, out):
    t = node["t"]
    if t in ("ref", "lex", "slot"):
        out.add((t, node["name"]))
    if t == "seq":
        for it in node["items"]:
            _refs(it["x"], out)
    elif t == "alt":
        for it in node["items"]:
            _refs(it, out)
    for k in ("x", "between"):
        if node.get(k):
            _refs(node[k], out)


def _check(book: _Book):
    """Every name a grammar uses is declared; every class root exists."""
    used = set()
    for prods in book.rules.values():
        for p in prods:
            _refs(p["body"], used)
    missing = [f"{t} {n!r}" for t, n in sorted(used) if (t == "ref" and n not in book.rules)
               or (t == "lex" and n not in book.lexicons) or (t == "slot" and n not in book.slots)]
    if missing:
        raise RuleError(f"undeclared grammar names: {', '.join(missing)}")
    for leaf, c in book.classes.items():
        if "grammar" in c["chain"] and c["root"] not in book.rules:
            raise RuleError(f"{c['file']}: klass({leaf!r}) root {c['root']!r} is not a rule")


def build(root: Path = RENDERER_RULES, use_cache: bool = True, extra: tuple = ()) -> dict:
    """The book as plain data: from the cache when the rule files are unchanged, else by evaluating them. ``extra``:
    languages whose folders are in ``root`` but not in index.star, appended to the registry for this book only (a reply
    of such a language is read with it; the registry's book never sees their lexicons)."""
    extra = tuple(extra)
    key = source_hash(root) + "".join(f"+{c}" for c in extra)
    cached = CACHE / f"book_{key}.json"
    if use_cache and cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    data = _evaluate(root, extra)
    data["source_hash"] = key
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        tmp.replace(cached)
    except OSError:
        pass
    return data
