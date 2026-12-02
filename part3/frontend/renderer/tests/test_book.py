"""The rule book (frontend/renderer/rules/): it loads, every declared example reads as declared (its value and / or its
words in each language given), the production that declares an example is the one that parses it, and the expression
language refuses what it should."""
import pytest

from frontend.renderer.engine import Context, engine
from frontend.renderer.spans import Span

E = engine()
EXAMPLES = E.examples


def _id(ex):
    return f"{ex['leaf']}:{ex['written']}"


def _sub(value, want):
    """every field of ``want`` is in ``value`` with that value (nested)"""
    if isinstance(want, dict):
        return isinstance(value, dict) and all(k in value and _sub(value[k], v) for k, v in want.items())
    if isinstance(want, list):
        return isinstance(value, list) and len(value) == len(want) and all(_sub(a, b) for a, b in zip(value, want))
    return value == want


@pytest.mark.parametrize("ex", EXAMPLES, ids=[_id(e) for e in EXAMPLES])
def test_example(ex):
    klass = E.classes[ex["leaf"]]
    parses = E.grammar.parse(klass["root"], ex["written"])
    assert parses, f"{ex['written']!r} does not parse as {ex['leaf']} ({ex['file']})"
    p = parses[0]
    if ex.get("rule"):
        assert ex["rule"] in p.ids, f"{ex['written']!r} is parsed by {p.ids}, not {ex['rule']}"
    if ex.get("value") is not None:
        assert _sub(p.value, ex["value"]), f"{ex['written']!r}: value {p.value} lacks {ex['value']}"
    words = (ex.get("before") or "").split() + ex["written"].split() + (ex.get("after") or "").split()
    i = len((ex.get("before") or "").split())
    sub = {f"{ex['leaf']}.{ex['attr']}": 1.0} if ex.get("attr") else {}
    span = Span(i, i + len(ex["written"].split()), ex["leaf"], ("en",) * len(ex["written"].split()), sub)
    for lang, says in (ex.get("says") or {}).items():
        got = E.read(p.value, lang, Context(words, span.i, span.j, ex["written"], span))
        assert got == says, f"{ex['written']!r} in {lang}: {got!r}, want {says!r}"


def test_ids_unique():
    ids = [p["id"] for prods in E.data["rules"].values() for p in prods]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("src", ["__import__('os')", "x.__class__", "[i for i in x]", "lambda: 1", "x._private"])
def test_expression_language_refuses(src):
    from frontend.renderer.expr import ExprError, compile_expr
    with pytest.raises(ExprError):
        compile_expr(src)
