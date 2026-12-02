"""SIDOPS (20-sim's equation language) support.

Used to import 20-sim models: a library element from a ``.emx`` file becomes a
``Sidops`` component that keeps its original port declarations and equations.
Supported: parameters/constants/variables/initialequations/equations sections,
``int(x[, x0])``, ``ddt(x)``, ``if … then … else … end``, ``and/or/not``, the
usual math functions, ``time``, ``limit``, ``step``, ``ramp``, ``timeevent``
(ignored), port variables of signal, bond-graph (``p.e``, ``p.f``) and iconic
ports (electric ``u, i``; rotation ``omega, T``; translation ``v, F``; psi and
delta ports).  Not supported: vectors/matrices, ``code`` sections, events.
"""
from __future__ import annotations

import re

import sympy as sp

from . import expr as ex
from . import library as lib
from .library import PortDef, ParamDef

DOMAIN_VARS = {
    "electric": ("u", "i"),
    "rotation": ("omega", "T"),
    "translation": ("v", "F"),
    "power": ("e", "f"),
}
_DOMAINS = {"electric": "electric", "rotation": "rotation", "translation": "translation",
            "mechanical": "translation", "translational": "translation", "rotational": "rotation"}


class SidopsError(ValueError):
    pass


# ----------------------------------------------------------------------------
# port declarations


_PORT_WORDS = {"duplicatable", "knot", "none", "in", "out", "delta", "psi",
               "real", "integer", "boolean"}


def parse_port_decls(text: str) -> list[dict]:
    """'signal in input; power out p; electric delta in p1;' -> list of dicts.
    Also 'signal real in a, b;' and 'signal knot in input [1];'."""
    out = []
    for raw in re.split(r";", text or ""):
        vector = bool(re.search(r"\[(?!\s*1\s*\])[^\]]*\]", raw))
        words = re.sub(r"\[[^\]]*\]", " ", raw).replace(",", " ").split()
        if not words:
            continue
        kind = words[0].lower()
        flags = {w.lower() for w in words[1:] if w.lower() in _PORT_WORDS}
        names = [w for w in words[1:] if w.lower() not in _PORT_WORDS]
        direction = "out" if "out" in flags else "in"
        if not names:
            out.append({"kind": "unsupported", "name": "", "decl": raw.strip()})
            continue
        for name in names:
            if kind == "signal":
                out.append({"kind": "signal", "dir": direction, "name": name, "vector": vector})
            elif kind == "power":
                out.append({"kind": "power", "dir": direction, "name": name, "vector": vector})
            elif kind in _DOMAINS:
                out.append({"kind": "term", "domain": _DOMAINS[kind], "delta": "delta" in flags,
                            "dir": direction, "name": name, "vector": vector})
            else:
                out.append({"kind": "unsupported", "name": name, "decl": raw.strip()})
    return out


def port_defs_from_decls(decls: list[dict]) -> list[PortDef]:
    pds = []
    for d in decls:
        if d["kind"] == "signal":
            pds.append(PortDef(d["name"], "in" if d["dir"] == "in" else "out",
                               side="left" if d["dir"] == "in" else "right"))
        elif d["kind"] == "power":
            pds.append(PortDef(d["name"], "bond", side="left" if d["dir"] == "in" else "right"))
        elif d["kind"] == "term":
            if d["delta"]:
                pds.append(PortDef(d["name"] + "_high", "term", d["domain"], side="top"))
                pds.append(PortDef(d["name"] + "_low", "term", d["domain"], side="bottom"))
            else:
                pds.append(PortDef(d["name"], "term", d["domain"],
                                   side="left" if d["dir"] == "in" else "right"))
    return pds


# ----------------------------------------------------------------------------
# code translation


_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/|\"[^\"]*\"|'[^']*'", re.S)


def strip_comments(code: str) -> str:
    """Remove '// ...', '/* ... */' and "..." comments (a quoted string on its own
    is a comment in SIDOPS) in one left-to-right pass, so that '//' inside a
    string or a quote inside a comment is handled; 'single-quoted' string
    values are kept.  Line breaks are kept."""
    def repl(m):
        s = m.group(0)
        if s.startswith("'"):
            return s
        return " " + "\n" * s.count("\n")
    return _COMMENT.sub(repl, code.replace("\r\n", "\n").replace("\r", "\n"))


SECTIONS = ("parameters", "constants", "variables", "initialequations", "equations", "code",
            "interface", "implementation", "initialvalues", "finalequations")


def split_sections(code: str) -> dict[str, list[str]]:
    code = strip_comments(code)
    code = re.sub(r"\bimplementation_end\s*;?", "", code)
    out = {k: [] for k in SECTIONS}
    pattern = re.compile(r"\b(" + "|".join(SECTIONS) + r")\b", re.I)
    pos = 0
    cur = "equations"
    chunks = []
    for m in pattern.finditer(code):
        # only treat as a section header when it starts a line
        line_start = code.rfind("\n", 0, m.start()) + 1
        if code[line_start:m.start()].strip():
            continue
        chunks.append((cur, code[pos:m.start()]))
        cur = m.group(1).lower()
        pos = m.end()
    chunks.append((cur, code[pos:]))
    for sec, text in chunks:
        stmts = _split_statements(text)
        if sec in ("equations", "initialequations"):
            stmts = fold_if_statements(stmts)
        out[sec].extend(stmts)
    return out


_ASSIGN = re.compile(r"(?<![=<>!])=(?!=)")


def _if_tokens(stmts: list[str]) -> list[tuple]:
    """Split statements into ('if', cond) / ('else',) / ('end',) / ('stmt', text) tokens."""
    toks = []
    for st in stmts:
        rest = st.strip()
        while rest:
            m = re.match(r"^if\b(.*?)\bthen\b(.*)$", rest, re.S)
            if m:
                toks.append(("if", m.group(1).strip()))
                rest = m.group(2).strip()
                continue
            m = re.match(r"^else\b(.*)$", rest, re.S)
            if m:
                toks.append(("else",))
                rest = m.group(1).strip()
                continue
            m = re.match(r"^end\b(.*)$", rest, re.S)
            if m:
                toks.append(("end",))
                rest = m.group(1).strip()
                continue
            toks.append(("stmt", rest))
            break
    return toks


def fold_if_statements(stmts: list[str]) -> list[str]:
    """'if C then x = A; else x = B; end;' (statement level) -> 'x = if C then A else B end'.

    If-statements may be nested (20-sim manual listing B.7).  A variable that is
    assigned in only one branch would keep its previous value in 20-sim, which
    equations cannot express, so that is an error."""
    toks = _if_tokens(stmts)
    pos = 0

    def block():
        nonlocal pos
        out = []
        while pos < len(toks):
            tok = toks[pos]
            if tok[0] in ("else", "end"):
                return out
            pos += 1
            if tok[0] == "stmt":
                out.append(tok[1])
                continue
            cond = tok[1]
            then_part = block()
            else_part = []
            if pos < len(toks) and toks[pos][0] == "else":
                pos += 1
                else_part = block()
            if pos < len(toks) and toks[pos][0] == "end":
                pos += 1
            out.extend(_merge_branches(cond, then_part, else_part))
        return out

    out = block()
    if pos < len(toks):             # a stray 'else' or 'end'
        raise SidopsError(f"'{toks[pos][0]}' without a matching 'if'")
    return out


def _merge_branches(cond: str, then_part: list[str], else_part: list[str]) -> list[str]:
    def assigns(part):
        d = {}
        for a in part:
            m = _ASSIGN.search(a)
            if m is None:
                raise SidopsError(f"'{a}' inside an if-statement is not an equation")
            lhs = " ".join(a[:m.start()].split())
            if lhs in d:
                raise SidopsError(f"'{lhs}' is assigned twice in one branch of an if-statement")
            d[lhs] = a[m.end():].strip()
        return d
    ta, ea = assigns(then_part), assigns(else_part)
    out = []
    for var in dict.fromkeys(list(ta) + list(ea)):
        if var not in ta or var not in ea:
            raise SidopsError(
                f"'{var}' is assigned in only one branch of the if-statement 'if {cond} then'; "
                f"assign it in both the then- and the else-branch (20-sim would keep its "
                f"previous value, which is not supported)")
        out.append(f"{var} = if {cond} then {ta[var]} else {ea[var]} end")
    return out


def _split_statements(text: str) -> list[str]:
    stmts, depth, cur = [], 0, ""
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == ";" and depth == 0:
            if cur.strip():
                stmts.append(" ".join(cur.split()))
            cur = ""
        else:
            cur += ch
    if cur.strip():
        stmts.append(" ".join(cur.split()))
    return stmts


_DECL = re.compile(r"^(real|integer|boolean|string)\s+(.*)$", re.I)
_QUAL = ("global", "hidden", "interesting", "parameter", "state", "constant", "input", "output")


def parse_decl(st: str):
    """'real hidden k = 0.6 {N.m/A}' -> (type, name, value or None, unit)."""
    m = _DECL.match(st.strip())
    if not m:
        return None
    typ, rest = m.group(1).lower(), m.group(2)
    unit = ""
    um = re.search(r"\{([^}]*)\}", rest)
    if um:
        unit = um.group(1).split(",")[-1].strip()
        rest = rest[:um.start()] + rest[um.end():]
    words = rest.split("=", 1)
    lhs = [w for w in words[0].split() if w.lower() not in _QUAL]
    if not lhs:
        return None
    name = lhs[-1]
    value = words[1].strip() if len(words) > 1 else None
    return typ, name, value, unit


def parse_decls(st: str) -> list[tuple]:
    """Declarations, also comma lists ('real hidden a1, t1;', 'real a = 1, b = 2 {m};')
    -> [(type, name, value or None, unit, is_global)]."""
    m = _DECL.match(st.strip())
    if not m:
        return []
    typ, rest = m.group(1), m.group(2)
    words = rest.split()
    quals = []
    while words and words[0].lower() in _QUAL:
        quals.append(words.pop(0).lower())
    parts, depth, cur = [], 0, ""
    for ch in " ".join(words):          # split on commas outside (), [] and {units}
        depth += ch in "([{"
        depth -= ch in ")]}"
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    out = []
    for part in parts:
        dcl = parse_decl(f"{typ} {part}")
        if dcl is not None:
            out.append(dcl + ("global" in quals,))
    return out


def global_parameters(code: str) -> list[tuple]:
    """'real global K = 3;' parameter declarations of a SIDOPS model -> [(name, value, unit)]."""
    try:
        sec = split_sections(code)
    except SidopsError:
        return []
    out = []
    for st in sec["parameters"] + sec["constants"]:
        for typ, name, value, unit, glob in parse_decls(st):
            if glob and value is not None and typ.lower() != "string":
                out.append((name, translate_expr(value, lambda i, x: "0", lambda i: "0").strip(), unit))
    return out


def _find_call(text: str, fname: str):
    """Find 'fname(' at a word boundary; return (start, open_paren, close_paren) or None."""
    for m in re.finditer(rf"(?<![\w.]){fname}\s*\(", text):
        start, op = m.start(), m.end() - 1
        depth = 0
        for i in range(op, len(text)):
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
                if depth == 0:
                    return start, op, i
        raise SidopsError(f"unbalanced parentheses in '{text}'")
    return None


def _split_args(s: str) -> list[str]:
    args, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            args.append(cur)
            cur = ""
        else:
            cur += ch
    args.append(cur)
    return [a.strip() for a in args]


def _strip_parens(c: str) -> str:
    c = c.strip()
    while c.startswith("(") and c.endswith(")"):
        depth = 0
        for i, ch in enumerate(c):
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0 and i < len(c) - 1:
                return c
        c = c[1:-1].strip()
    return c


def _convert_cond(c: str) -> str:
    c = _strip_parens(c)
    parts = _split_kw(c, "or")
    if len(parts) > 1:
        return "(" + " | ".join(f"({_convert_cond(p)})" for p in parts) + ")"
    parts = _split_kw(c, "and")
    if len(parts) > 1:
        return "(" + " & ".join(f"({_convert_cond(p)})" for p in parts) + ")"
    if re.match(r"^not\b", c):
        return f"~({_convert_cond(c[3:])})"
    if "==" in c:
        a, b = c.split("==", 1)
        return f"Eq({a}, {b})"
    if "<>" in c:
        a, b = c.split("<>", 1)
        return f"Ne({a}, {b})"
    if not re.search(r"[<>]|==|!=", c):
        return f"Ne({c}, 0)"        # a boolean variable or parameter (1 = true)
    return c


def _top_level(text: str) -> str:
    """The parts of an expression outside parentheses and if ... end."""
    out, depth, ifd = "", 0, 0
    for t in re.split(r"(\bif\b|\bend\b|[()])", text):
        if t == "(":
            depth += 1
        elif t == ")":
            depth -= 1
        elif t == "if":
            ifd += 1
        elif t == "end":
            ifd -= 1
        elif depth == 0 and ifd == 0:
            out += t
    return out


def is_boolean_expr(text: str) -> bool:
    """'a > b', 'x and not y', ...: a condition used as a value."""
    return bool(re.search(r"\b(and|or|not)\b|[<>]|==", _top_level(_strip_parens(text))))


def _split_kw(c: str, kw: str) -> list[str]:
    parts, depth, cur, i = [], 0, "", 0
    toks = re.split(rf"(\b{kw}\b|[()])", c)
    for t in toks:
        if t == "(":
            depth += 1
        elif t == ")":
            depth -= 1
        if t == kw and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += t
    parts.append(cur)
    return [p for p in parts if p.strip()] if len(parts) > 1 else [c]


def convert_if(expr: str) -> str:
    """'if C then A else B end' (nested) -> Piecewise((A, C), (B, True))."""
    toks = re.split(r"(\bif\b|\bthen\b|\belse\b|\bend\b)", expr)
    pos = [0]

    def parse_seq(stop):
        out = ""
        while pos[0] < len(toks):
            t = toks[pos[0]]
            if t in stop:
                return out
            pos[0] += 1
            if t == "if":
                cond = parse_seq(("then",))
                pos[0] += 1
                a = parse_seq(("else", "end"))
                b = "0"
                if pos[0] < len(toks) and toks[pos[0]] == "else":
                    pos[0] += 1
                    b = parse_seq(("end",))
                pos[0] += 1  # end
                out += f"Piecewise(({a}, {_convert_cond(cond)}), ({b}, True))"
            else:
                out += t
        return out
    return parse_seq(())


def _lhs_ddt_to_int(lhs: str, rhs: str) -> tuple[str, str]:
    """'ddt(x, x0) = f' (a state equation) -> 'x = int(f, x0)'."""
    hit = _find_call(lhs, "ddt")
    if hit is None or lhs[:hit[0]].strip() or lhs[hit[2] + 1:].strip():
        return lhs, rhs
    args = _split_args(lhs[hit[1] + 1:hit[2]])
    if len(args) > 2:
        raise SidopsError(f"ddt() takes at most 2 arguments: '{lhs.strip()}'")
    init = args[1] if len(args) > 1 else "0"
    return args[0], f"int({rhs.strip()}, {init})"


FUNC_MAP = {"time": "t", "sampletime": "sampletime", "true": "1", "false": "0"}


def translate_expr(text: str, int_handler, ddt_handler) -> str:
    """Translate one SIDOPS expression to Bondsim expression syntax."""
    s = text
    # int(...) and ddt(...): innermost first
    while True:
        hit = _find_call(s, "int")
        if hit is None:
            break
        st, op, cl = hit
        args = _split_args(s[op + 1:cl])
        inner = translate_expr(args[0], int_handler, ddt_handler)
        init = args[1] if len(args) > 1 else "0"
        s = s[:st] + int_handler(inner, init) + s[cl + 1:]
    while True:
        hit = _find_call(s, "ddt")
        if hit is None:
            break
        st, op, cl = hit
        args = _split_args(s[op + 1:cl])
        inner = translate_expr(args[0], int_handler, ddt_handler)
        s = s[:st] + ddt_handler(inner) + s[cl + 1:]
    for fn in ("timeevent", "event", "frequencyevent"):
        while True:
            hit = _find_call(s, fn)
            if hit is None:
                break
            s = s[:hit[0]] + "0" + s[hit[2] + 1:]
    s = convert_if(s)
    s = re.sub(r"<>", "!=", s)
    s = re.sub(r"(?<=[\w)\]])\s+mod\b", " % ", s)      # infix:  a mod b
    s = re.sub(r"\btime\b", "__time__", s)
    s = re.sub(r"\btrue\b", "1", s)
    s = re.sub(r"\bfalse\b", "0", s)
    s = re.sub(r"(?<![\w.])mod\s*\(", "Mod(", s)        # function: mod(a, b)
    return s


# ----------------------------------------------------------------------------
# component


def _ports(params):
    return port_defs_from_decls(parse_port_decls(params.get("ports", "")))


EXTRA_FUNCS = {"Piecewise": sp.Piecewise, "Eq": sp.Eq, "Ne": sp.Ne, "Mod": sp.Mod, "true": sp.true,
               "True": sp.true,
               "round": lambda x: sp.sign(x) * sp.floor(sp.Abs(x) + sp.Rational(1, 2)),
               "g_n": sp.Float(9.80665)}     # 20-sim's predefined standard gravity
# names of the expression language that are not SIDOPS names ('t' would silently be time)
_KNOWN = (set(ex.FUNCTIONS) - {"t", "time"}) | set(EXTRA_FUNCS)


def check_names(text: str, scope: dict):
    """Report names that are neither declared nor known functions, instead of
    letting sympy turn them into something else (E -> 2.718.., I -> sqrt(-1),
    random(..) -> an undefined function that fails only when simulating)."""
    for m in re.finditer(r"(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*(\()?", text):
        name = m.group(1)
        if name in scope or (name in _KNOWN and "." not in name):
            continue
        if m.group(2):
            raise SidopsError(f"20-sim function '{name}()' is not supported")
        raise SidopsError(f"unknown name '{name}' in '{text.strip()}'")


@lib.register("Sidops", "20-sim equation model (SIDOPS)", "Imported", _ports,
              [ParamDef("type", "", "", "original 20-sim type name", "text"),
               ParamDef("ports", "signal in input; signal out output;", "", "20-sim port declarations",
                        "text"),
               ParamDef("code", "equations\n    output = input;\n", "", "20-sim equations", "code")],
              {"kind": "block", "text": "eq"})
def _sidops(ctx):
    """An element imported from a 20-sim model, described by its original SIDOPS
    equations and port declarations. Edit the code to change parameters."""
    try:
        _generate(ctx)
    except SidopsError as err:
        ctx.error(str(err))


def _generate(ctx):
    decls = parse_port_decls(ctx.Pstr("ports"))
    for d in decls:
        if d["kind"] == "unsupported":
            ctx.error(f"unsupported port type: {d['decl']}")
        if d.get("vector"):
            ctx.error(f"vector/multibond port '{d['name']}' is not supported")
    sec = split_sections(ctx.Pstr("code"))
    if sec["code"]:
        ctx.error("'code' sections (imperative code) are not supported")
    if sec["finalequations"]:
        ctx.C.warnings.append(f"{ctx.path}: 'finalequations' (run after the simulation) are ignored")
    physical = any(d["kind"] in ("power", "term") for d in decls)
    from .expr import T as _TIME
    scope: dict = dict(EXTRA_FUNCS)
    scope["__time__"] = _TIME
    pre_port = set(scope)
    # ports
    for d in decls:
        n = d["name"]
        if d["kind"] == "signal":
            if d["dir"] == "in":
                scope[n] = ctx.inp(n)
            else:
                scope[n] = ctx.out_implicit(n)
        elif d["kind"] == "power":
            e, f_in = ctx.bond(n)
            scope[f"{n}.e"] = e
            scope[f"{n}.f"] = f_in if d["dir"] == "in" else -f_in
        else:
            a, th = DOMAIN_VARS[d["domain"]]
            if d["delta"]:
                vh, ih = ctx.term(n + "_high")
                vl, il = ctx.term(n + "_low")
                ctx.eq(ih + il, 0)
                across, thr = vh - vl, ih
            else:
                across, thr = ctx.term(n)
            scope[f"{n}.{a}"] = across
            scope[f"{n}.{th}"] = thr if d["dir"] == "in" else -thr
            # .e/.f always work: the effort is u, T or F, the flow i, omega or v
            eff, flo = (a, th) if d["domain"] == "electric" else (th, a)
            scope[f"{n}.e"], scope[f"{n}.f"] = scope[f"{n}.{eff}"], scope[f"{n}.{flo}"]
            if d["domain"] == "electric":
                scope[f"{n}.v"] = across
    port_vars = {k for k in scope if k not in pre_port}
    scope["sampletime"] = sp.Float(float(ctx.C.settings.get("discrete_ts", 0.0005)))
    # parameters and constants
    outer = ctx.scope()     # project globals and parameters of the enclosing submodels
    for typ, name, value, _unit, glob in [d for st in sec["parameters"] + sec["constants"]
                                          for d in parse_decls(st)]:
        if typ == "string":
            continue
        if glob and name in outer:
            scope[name] = outer[name]
            continue
        if glob and value is None:
            raise SidopsError(f"global parameter '{name}' is not defined (no 'real global "
                              f"{name} = ...' in the model and no global parameter '{name}')")
        value = translate_expr(value or "0", lambda i, x: "0", lambda i: "0")
        check_names(value, scope)
        scope[name] = ctx.local_param(name, value, scope)
    init_done = _initial_equations_as_parameters(ctx, sec["initialequations"], scope)
    # variables
    for typ, name, _v, _u, glob in [d for st in sec["variables"] for d in parse_decls(st)]:
        if typ == "string":
            continue
        if glob:
            raise SidopsError(f"global variable '{name}' is not supported")
        if name not in scope:
            scope[name] = ctx.var(name)
    counter = [0]

    def parse(text):
        check_names(text, scope)
        return ctx.parse(text, scope)

    def int_handler(inner, init):
        counter[0] += 1
        name = f"int{counter[0]}"
        der = parse(inner)
        x0 = parse(translate_expr(init, lambda i, x: "0", lambda i: "0"))
        s = ctx.state(name, x0, der, storage=physical)
        key = f"__int{counter[0]}__"
        scope[key] = s
        return key

    def ddt_handler(inner):
        counter[0] += 1
        key = f"__ddt{counter[0]}__"
        scope[key] = ctx.deriv(parse(inner))
        return key

    all_eq_text = " ".join(sec["initialequations"] + sec["equations"])
    for d in decls:
        if d["kind"] == "signal" and d["dir"] != "in" and not re.search(
                rf"(?<![\w.]){re.escape(d['name'])}(?![\w])", all_eq_text):
            ctx.C.warnings.append(f"{ctx.path}: output '{d['name']}' has no equation; set to 0")
            ctx.eq(scope[d["name"]], 0)
    equations = []
    for st in [st for st in sec["initialequations"] if st not in init_done] + sec["equations"]:
        if re.match(r"^\s*(sum|equal)\s*\(", st):
            ctx.error("junction equations (sum/equal/direct/collect) are only supported for "
                      "20-sim 0- and 1-junctions")
        # split on the first '=' that is not part of '==', '<=', '>='
        m = re.search(r"(?<![=<>!])=(?!=)", st)
        if m is None:
            ctx.C.warnings.append(f"{ctx.path}: ignored statement '{st}' (not an equation)")
            continue
        equations.append(_lhs_ddt_to_int(st[:m.start()], st[m.end():]))
    # equations are not ordered: an undeclared variable may be used before the
    # equation that defines it
    for lhs, _rhs in equations:
        lname = lhs.strip()
        if re.fullmatch(r"[A-Za-z_]\w*", lname) and lname not in scope:
            scope[lname] = ctx.var(lname)
    equations = _implicit_ddt_as_states(ctx, equations, scope, port_vars)
    used_names: set = set()
    for lhs, rhs in equations:
        if is_boolean_expr(rhs):
            rhs = f"if {rhs} then 1 else 0 end"
        lhs_t = translate_expr(lhs, int_handler, ddt_handler)
        rhs_t = translate_expr(rhs, int_handler, ddt_handler)
        rhs_e = parse(rhs_t)
        lname = " ".join(lhs_t.split())
        if lname in port_vars:
            rhs_e = _as_source(ctx, lname, rhs_e, used_names)
        ctx.eq(parse(lhs_t), rhs_e)


_DDT_VAR = re.compile(r"(?<![\w.])ddt\s*\(\s*([A-Za-z_]\w*)\s*(?:,\s*([^()]*?))?\s*\)")


def _implicit_ddt_as_states(ctx, equations: list, scope: dict, port_vars: set) -> list:
    """'beta*tauD*ddt(uD) + uD = kp*tauD*ddt(error)': ddt() of a variable that no
    equation defines explicitly (it is only known through its derivative) makes
    that variable a state, v = int(dv), with dv solved from the equation.
    Differentiating it instead would need the derivative of a derivative."""
    explicit = {" ".join(lhs.split()) for lhs, _ in equations}
    plain = {n for n, s in scope.items() if isinstance(s, sp.Symbol) and s.name == f"{ctx.path}.{n}"
             and s.name not in ctx.C.params.entries and n not in port_vars and n not in explicit}
    inits: dict = {}

    def repl(m):
        v = m.group(1)
        if v not in plain:
            return m.group(0)
        if m.group(2):
            inits[v] = m.group(2)
        inits.setdefault(v, "0")
        return f"__dv_{v}__"
    out = [(_DDT_VAR.sub(repl, lhs), _DDT_VAR.sub(repl, rhs)) for lhs, rhs in equations]
    for v, init in inits.items():
        scope[f"__dv_{v}__"] = ctx.var(f"ddt_{v}")
        out.append((v, f"int(__dv_{v}__, {init})"))
    return out


def _initial_equations_as_parameters(ctx, stmts: list[str], scope: dict) -> set:
    """Initial equations are computed once, at the start of the simulation.  An
    initial equation 'x = f' whose f only uses parameters (the usual case:
    derived constants) makes x a derived parameter.  Other initial equations
    would be evaluated continuously, which is not the same: warn."""
    t0 = repr(float(ctx.C.settings.get("t_start", 0.0)))
    no_int = (lambda i, x: "0", lambda i: "0")
    pending = []
    for st in stmts:
        m = _ASSIGN.search(st)
        name = st[:m.start()].strip() if m else ""
        if re.fullmatch(r"[A-Za-z_]\w*", name) and name not in scope:
            pending.append((name, st[m.end():], st))
    done: set = set()
    progress = True
    while pending and progress:
        progress = False
        for item in list(pending):
            name, rhs, st = item
            if re.search(r"(?<![\w.])(int|ddt)\s*\(", rhs):
                continue
            if is_boolean_expr(rhs):
                rhs = f"if {rhs} then 1 else 0 end"
            text = re.sub(r"\b__time__\b", t0, translate_expr(rhs, *no_int))
            try:
                check_names(text, scope)
                e = ctx.parse(text, scope)
            except (SidopsError, Exception):
                continue        # uses a name that is not (yet) known
            if not all(s.name in ctx.C.params.entries for s in sp.sympify(e).free_symbols):
                continue
            scope[name] = ctx.local_param(name, text, scope)
            ctx.observe(name, scope[name])
            pending.remove(item)
            done.add(st)
            progress = True
    for _name, _rhs, st in pending:
        ctx.C.warnings.append(f"{ctx.path}: initial equation '{st}' does not only depend on "
                              f"parameters; it is evaluated during the whole simulation")
    return done


def _as_source(ctx, port_var: str, rhs, used_names: set):
    """A port variable imposed by parameters and time only ('p.u = U',
    'output = A*sin(omega*time)') is an independent input of the model, like
    the native sources: register it as a source so that it can be chosen as a
    linearization input.  It is named after the parameter when the right-hand
    side is a single parameter (as native sources are), else '<port var>_source'."""
    from .expr import T as _TIME
    rhs = sp.sympify(rhs)
    params = ctx.C.params
    syms = rhs.free_symbols
    is_param = {s: s.name in params.entries and params.symbol(s.name) == s for s in syms}
    if not any(is_param.values()) or not all(is_param.get(s, False) or s == _TIME for s in syms):
        return rhs              # a fixed number (e.g. a ground) or depends on the model
    try:
        if sp.diff(rhs, _TIME).has(sp.Derivative):
            return rhs
    except Exception:
        return rhs
    name = rhs.name.rsplit(".", 1)[-1] if isinstance(rhs, sp.Symbol) else f"{port_var}_source"
    if name in used_names:
        name = f"{port_var}_source"
    if name in used_names:
        return rhs
    used_names.add(name)
    return ctx.source(name, rhs)
