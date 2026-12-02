"""The safe subset of Python a rule-file expression may use, checked once per expression: literals, names, arithmetic,
comparisons, ``and`` / ``or`` / ``not``, ``x if c else y``, indexing and slicing, list / tuple / dict literals, calls, and a
few string methods. No imports, other attributes, dunder names, comprehensions, lambdas or assignment. Both expression
languages check with it: the span renderer's (``frontend/renderer/expr.py``) and the legacy rulebook's
(``frontend/common/reading/rulebook/expr.py``). Its own module so the renderer does not load the legacy rulebook package."""
from __future__ import annotations

import ast

_NODES = (
    ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.UnaryOp, ast.Not, ast.USub, ast.UAdd, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In,
    ast.NotIn, ast.Is, ast.IsNot, ast.IfExp, ast.Call, ast.keyword, ast.Name, ast.Load, ast.Constant, ast.List, ast.Tuple,
    ast.Dict, ast.Subscript, ast.Slice, ast.JoinedStr, ast.FormattedValue, ast.Attribute,
)
# string / list methods an expression may call
_METHODS = {"endswith", "startswith", "replace", "strip", "rstrip", "lstrip", "lower", "upper", "split", "join", "isdigit",
            "isupper", "islower", "get", "count", "partition", "rsplit", "format"}


class ExprError(ValueError):
    pass


def check(tree: ast.AST, src: str):
    """Raise ExprError at the first node of ``tree`` (parsed from ``src``) outside the subset."""
    for node in ast.walk(tree):
        if not isinstance(node, _NODES):
            raise ExprError(f"not allowed in a rule expression: {type(node).__name__} in {src!r}")
        if isinstance(node, ast.Attribute) and (node.attr not in _METHODS or node.attr.startswith("_")):
            raise ExprError(f"not allowed in a rule expression: .{node.attr} in {src!r}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ExprError(f"not allowed in a rule expression: {node.id} in {src!r}")
