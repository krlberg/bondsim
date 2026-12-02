"""Parsing of user-typed expressions, vectors and matrices into sympy.

The expression language is deliberately close to the one used in 20-sim and
MATLAB: ``^`` is power, the usual math functions are available, ``t`` is time
and ``pi`` is pi.  Names that are not known in the current scope raise
:class:`ExprError` so typos are reported instead of silently becoming symbols.
"""
from __future__ import annotations

import re

import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr as _sp_parse,
    standard_transformations,
    convert_xor,
)

T = sp.Symbol("t", real=True)  # simulation time


class ExprError(ValueError):
    pass


def _limit(x, lo, hi):
    return sp.Min(sp.Max(x, lo), hi)


def _step(t0=0):
    return sp.Heaviside(T - t0, 1)


def _ramp(t0=0):
    return sp.Max(T - t0, 0)


FUNCTIONS: dict[str, object] = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "atan2": sp.atan2,
    "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "exp": sp.exp, "log": sp.log, "ln": sp.log, "log10": lambda x: sp.log(x, 10),
    "sqrt": sp.sqrt, "abs": sp.Abs, "sign": sp.sign, "sgn": sp.sign,
    "min": sp.Min, "max": sp.Max, "floor": sp.floor, "ceil": sp.ceiling,
    "limit": _limit, "sat": _limit, "step": _step, "ramp": _ramp,
    "heaviside": lambda x: sp.Heaviside(x, 1),
    "pi": sp.pi, "e": sp.E, "inf": sp.oo, "true": sp.true, "false": sp.false,
    "t": T, "time": T,
}

_TRANSFORMS = standard_transformations + (convert_xor,)
_GLOBALS: dict = {}
exec("from sympy import *", _GLOBALS)  # noqa: S102 - needed by sympy's parser


def parse(text: str, scope: dict[str, sp.Basic] | None = None) -> sp.Expr:
    """Parse ``text`` with the names in ``scope`` (name -> sympy object)."""
    if isinstance(text, (int, float)):
        return sp.Float(text) if isinstance(text, float) else sp.Integer(text)
    src = str(text).strip()
    if not src:
        raise ExprError("empty expression")
    scope = scope or {}
    # names with dots (e.g. Motor.R) are allowed in scope: map them to safe ids
    local: dict[str, object] = dict(FUNCTIONS)
    rename = {}
    for i, (name, obj) in enumerate(sorted(scope.items(), key=lambda kv: -len(kv[0]))):
        if re.fullmatch(r"[A-Za-z_]\w*", name):
            local[name] = obj
        else:
            safe = f"__s{i}__"
            rename[name] = safe
            local[safe] = obj
    for name, safe in rename.items():
        src = re.sub(rf"(?<![\w.]){re.escape(name)}(?![\w])", safe, src)
    # unknown names that happen to be sympy constants would silently get a value (I = sqrt(-1), E, ...)
    for name in sorted(set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", src))):
        if name not in local and isinstance(_GLOBALS.get(name), sp.Basic):
            raise ExprError(f"unknown name '{name}' in '{text}'")
    try:
        expr = _sp_parse(src, local_dict=local, global_dict=_GLOBALS,
                         transformations=_TRANSFORMS, evaluate=True)
    except Exception as exc:  # sympy raises many kinds of errors
        raise ExprError(f"cannot parse '{text}': {exc}") from None
    if isinstance(expr, (list, tuple)):
        raise ExprError(f"'{text}' is a list, a single value was expected")
    if isinstance(expr, str):
        raise ExprError(f"'{text}' is text, a number or expression was expected")
    if isinstance(expr, sp.Basic) and expr.has(sp.I):
        raise ExprError(f"'{text}' is a complex number")
    allowed = {T}
    for v in scope.values():
        if isinstance(v, sp.Symbol):
            allowed.add(v)
        elif isinstance(v, sp.Basic):
            allowed |= v.free_symbols
    if hasattr(expr, "free_symbols"):
        unknown = [s for s in expr.free_symbols if s not in allowed]
        if unknown:
            names = ", ".join(sorted(str(s) for s in unknown))
            raise ExprError(f"unknown name(s) in '{text}': {names}")
    return expr


def _split_items(row: str) -> list[str]:
    row = row.strip()
    if not row:
        return []
    if "," in row:
        return [p.strip() for p in _split_top(row, ",") if p.strip()]
    # MATLAB style: whitespace separates elements, but keep "a + b" together
    toks = row.split()
    items: list[str] = []
    for tok in toks:
        if items and (items[-1].endswith(("+", "-", "*", "/", "^", "(")) or
                      tok.startswith(("*", "/", "^", ")")) or
                      (tok[0] in "+-" and len(tok) == 1)):
            items[-1] += tok
        else:
            items.append(tok)
    return items


def _split_top(s: str, sep: str) -> list[str]:
    """Split on ``sep`` that is not inside brackets."""
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def parse_matrix(text: str, scope: dict | None = None) -> sp.Matrix:
    """Parse ``[1 2; 3 4]`` (MATLAB) or ``[[1,2],[3,4]]`` (Python) style."""
    src = str(text).strip()
    if not src:
        return sp.zeros(0, 0)
    if src.startswith("[["):
        inner = src[1:-1]
        rows = [r.strip()[1:-1] for r in _split_top(inner, ",")]
    else:
        if src.startswith("[") and src.endswith("]"):
            src = src[1:-1]
        rows = _split_top(src, ";")
    data = [[parse(item, scope) for item in _split_items(r)] for r in rows if r.strip()]
    if not data:
        return sp.zeros(0, 0)
    width = len(data[0])
    if any(len(r) != width for r in data):
        raise ExprError(f"rows of '{text}' have different lengths")
    return sp.Matrix(data)


def parse_vector(text: str, scope: dict | None = None) -> list[sp.Expr]:
    m = parse_matrix(text, scope)
    if m.shape[0] > 1 and m.shape[1] > 1:
        raise ExprError(f"'{text}' is a matrix, a vector was expected")
    return list(m)


def matrix_shape(text: str) -> tuple[int, int]:
    """Shape of a matrix string without needing to know the names inside."""
    src = str(text).strip()
    if not src:
        return (0, 0)
    if src.startswith("[["):
        rows = [r.strip()[1:-1] for r in _split_top(src[1:-1], ",")]
    else:
        if src.startswith("[") and src.endswith("]"):
            src = src[1:-1]
        rows = [r for r in _split_top(src, ";") if r.strip()]
    if not rows:
        return (0, 0)
    return (len(rows), len(_split_items(rows[0])))


def is_number(text: str) -> bool:
    try:
        float(str(text))
        return True
    except ValueError:
        return False
