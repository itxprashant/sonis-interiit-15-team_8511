"""The expression language of the rule files: conditions (``when``), computed names (``let``), values (``value``) and
spoken templates (``say``).

An expression is a Python expression restricted to a safe subset: literals, names, arithmetic, comparisons, ``and`` /
``or`` / ``not``, ``x if c else y``, indexing and slicing, list / tuple / dict literals, calls of functions the engine
provides by name, and a few string methods. No imports, attribute access other than those methods, comprehensions,
lambdas or assignment. A template is the text of an f-string: ``"{cardinal(d)} {month(mo)}"``.

Names resolve, in order, to: the ``let`` names of the rule, the fields of the value being read (a missing field is
``None``), and the functions of the language (``rulebook.functions``). Every expression is checked and compiled once,
when the rulebook loads; a rule that uses anything outside the subset fails at load with the rule's id.
"""
from __future__ import annotations

import ast

from frontend.common.reading.expr_subset import ExprError
from frontend.common.reading.expr_subset import check as _check


class Env(dict):
    """Names visible to an expression: a missing name is None (an absent field of the value)."""

    def __missing__(self, key):
        return None


def compile_expr(src: str, where: str = ""):
    """Expression source -> code object; evaluate with ``run(code, env)``."""
    try:
        tree = ast.parse(src.strip(), mode="eval")
    except SyntaxError as e:
        raise ExprError(f"{where}: cannot parse {src!r}: {e.msg}") from None
    try:
        _check(tree, src)
    except ExprError as e:
        raise ExprError(f"{where}: {e}") from None
    return compile(tree, f"<rule {where}>", "eval")


def compile_template(text: str, where: str = ""):
    """f-string text -> code object."""
    return compile_expr("f" + repr(text), where)


_GLOBALS = {"__builtins__": {}}


def run(code, env: Env):
    return eval(code, _GLOBALS, env)
