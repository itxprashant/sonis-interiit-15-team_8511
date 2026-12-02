"""The expression language of the rule files (when / let / value / say), checked by frontend/common/reading/expr_subset.py
as the legacy rulebook's is, with one change: a name in call position is a FUNCTION, any other name is a field of the value
or a let name (a missing field is None). So a value without an "ordinal" field never reads as the numerals' ordinal()
function. Pass a function to another by name: each("ordinal", nth).
"""
from __future__ import annotations

import ast
from functools import lru_cache

from frontend.common.reading.expr_subset import ExprError
from frontend.common.reading.expr_subset import check as _check

_FN = "fn_"


class _Calls(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name):
            node.func = ast.Subscript(value=ast.Name(id=_FN, ctx=ast.Load()), slice=ast.Constant(node.func.id), ctx=ast.Load())
        return node


@lru_cache(maxsize=4096)
def compile_expr(src: str, where: str = ""):
    try:
        tree = ast.parse(src.strip(), mode="eval")
    except SyntaxError as e:
        raise ExprError(f"{where}: cannot parse {src!r}: {e.msg}") from None
    try:
        _check(tree, src)
    except ExprError as e:
        raise ExprError(f"{where}: {e}") from None
    tree = ast.fix_missing_locations(_Calls().visit(tree))
    return compile(tree, f"<rule {where}>", "eval")


def compile_template(text: str, where: str = ""):
    return compile_expr("f" + repr(text), where)


class _Scope(dict):
    """names: fields / lets (env); calls: functions (fn_)."""

    def __init__(self, env, functions):
        super().__init__()
        self.env, self.functions = env, functions

    def __missing__(self, key):
        if key == _FN:
            return self.functions
        return self.env[key]


def run(code, env, functions=None):
    if functions is None:                       # an Env whose maps include the functions (grammar, readers)
        functions = getattr(env, "functions", None) or {}
    return eval(code, {"__builtins__": {}}, _Scope(env, functions))
