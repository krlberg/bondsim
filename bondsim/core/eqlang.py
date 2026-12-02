"""The small equation language used by Equation blocks.

Example::

    parameters
        k = 0.6;            // motor constant
    initialvalues
        x = 0;
    variables
        z;
    equations
        z = k * input;
        ddt(x) = -x + z;
        output = x;

Sections may appear in any order.  ``real`` before a name is accepted (as in
20-sim) and ignored.  Outputs and variables are computed from their equations;
the solver also handles equations that are not written in solved form.
"""
from __future__ import annotations

import re

import sympy as sp

SECTIONS = ("parameters", "initialvalues", "states", "variables", "equations", "constants")


def split_sections(code: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {s: [] for s in SECTIONS}
    cur = "equations"
    text = re.sub(r"//[^\n]*|#[^\n]*", "", code)
    text = re.sub(r"\{[^}\n]*\}", "", text)          # 20-sim unit annotations: k = 2 {N.m};
    stmts: list[tuple[str, str]] = []
    pending = ""        # statement continued on the next line
    open_end = False    # the last statement was not closed by ';'
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        word = line.rstrip(":").strip().lower()
        if word in SECTIONS and not pending:
            cur = word
            open_end = False
            continue
        if open_end and not pending and line[0] in "+*/^)" and stmts:
            pending = stmts.pop()[1] + " "       # a line starting with an operator continues
        parts = line.split(";")
        for part in parts[:-1]:
            part = (pending + part).strip()
            pending = ""
            if part:
                stmts.append((cur, part))
        last = (pending + parts[-1]).strip()
        pending = ""
        open_end = bool(last)
        if not last:
            continue
        if last[-1] in "+-*/^=,(" or last.count("(") > last.count(")") or last.count("[") > last.count("]"):
            pending = last + " "                 # unfinished: continues on the next line
        else:
            stmts.append((cur, last))
    if pending.strip():
        stmts.append((cur, pending.strip()))
    for sec, st in stmts:
        out[sec].append(re.sub(r"^(real|integer|boolean)\s+", "", st))
    out["parameters"] += out.pop("constants")
    out["initialvalues"] += out.pop("states")
    return out


def compile_equation_block(ctx):
    code = ctx.Pstr("code")
    sec = split_sections(code)
    scope: dict[str, sp.Basic] = {}
    # inputs
    for pd in ctx.port_defs():
        if pd.kind == "in":
            scope[pd.name] = ctx.inp(pd.name)
    # parameters: local parameter symbols registered as instance parameters
    for st in sec["parameters"]:
        name, _, val = st.partition("=")
        name = name.strip()
        if not name:
            continue
        scope[name] = ctx.local_param(name, val.strip() or "0", scope)
    # states
    states = {}
    for st in sec["initialvalues"]:
        name, _, val = st.partition("=")
        name = name.strip()
        states[name] = (val.strip() or "0")
        scope[name] = ctx.sym(name)
    # outputs and variables are unknowns
    outs = [pd.name for pd in ctx.port_defs() if pd.kind == "out"]
    for name in outs:
        scope[name] = ctx.sym(name)
    for st in sec["variables"]:
        name = st.split("=")[0].strip()
        if name and name not in scope:
            scope[name] = ctx.var(name)
    ders = {}
    eqs = []
    for st in sec["equations"]:
        if "=" not in st:
            ctx.error(f"equation without '=': {st}")
        lhs, rhs = st.split("=", 1)
        lhs = lhs.strip()
        m = re.fullmatch(r"ddt\s*\(\s*(\w+)\s*\)", lhs)
        if m:
            sname = m.group(1)
            if sname not in states:
                states[sname] = "0"
                scope[sname] = ctx.sym(sname)
            ders[sname] = rhs
            continue
        if re.fullmatch(r"[A-Za-z_]\w*", lhs) and lhs not in scope:
            scope[lhs] = ctx.var(lhs)   # implicit helper variable
        eqs.append((lhs, rhs))
    for sname, init in states.items():
        if sname not in ders:
            ctx.error(f"state '{sname}' has no ddt({sname}) = ... equation")
        ctx.state(sname, ctx.parse(init, scope), ctx.parse(ders[sname], scope))
    out_eqs = {}
    for lhs, rhs in eqs:
        l_expr = ctx.parse(lhs, scope)
        r_expr = ctx.parse(rhs, scope)
        if lhs.strip() in outs:
            out_eqs[lhs.strip()] = r_expr
        else:
            ctx.eq(l_expr, r_expr)
    for name in outs:
        if name in out_eqs:
            ctx.out(name, out_eqs[name])
        else:
            ctx.out_implicit(name)
