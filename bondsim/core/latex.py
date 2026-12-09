"""Symbolic state equations and transfer functions, written as LaTeX.

The equations are expressed in the model's parameter names (not their values), so
they can be compared with a hand derivation or pasted into a report (Overleaf etc.).

    sm = SymbolicModel(cm)
    sm.equations_latex()                       # differential equations (align environment)
    G = sm.transfer_function("Se.effort", "w.flow")
    G.latex()                                  # \\frac{...}{...}
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import sympy as sp
from sympy.printing.latex import LatexPrinter

from .compiler import CompiledModel
from .expr import T

S = sp.Symbol("s")

_GREEK = {"alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta",
          "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "pi", "rho", "sigma", "tau",
          "upsilon", "phi", "varphi", "chi", "psi", "omega", "Gamma", "Delta", "Theta", "Lambda",
          "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega"}


class SymbolicError(Exception):
    """The model cannot be written in this symbolic form (with the reason)."""


# ----------------------------------------------------------------------------
# names


def _word(w: str) -> str:
    """LaTeX for one name part: greek letters, single letters, or upright text."""
    if w in _GREEK:
        return "\\" + w
    if len(w) == 1:
        return w
    if w.isdigit():
        return w
    return "\\mathrm{" + w.replace("_", "\\_") + "}"


def pretty(name: str) -> str:
    """Readable LaTeX for a model name: ``omega_m`` -> ``\\omega_{m}``, ``Jw`` -> ``J_{w}``,
    ``R1`` -> ``R_{1}``, ``tau`` -> ``\\tau``, ``GY`` -> ``\\mathrm{GY}``."""
    name = name.strip()
    if not name:
        return "?"
    if "_" in name:
        head, tail = name.split("_", 1)
        if head and tail:
            return f"{pretty(head)}_{{{_sub(tail)}}}"
    if name in _GREEK:
        return "\\" + name
    m = re.fullmatch(r"([A-Za-z])([a-z]|[0-9]+)", name)
    if m and name not in _GREEK:
        return f"{m.group(1)}_{{{m.group(2)}}}"
    m = re.fullmatch(r"([a-z]+)([0-9]+)", name)
    if m and m.group(1) in _GREEK:
        return f"\\{m.group(1)}_{{{m.group(2)}}}"
    return _word(name)


def _sub(text: str) -> str:
    """Subscript text: words joined with commas."""
    parts = [p for p in re.split(r"[_.]", text) if p]
    return ",".join(_word(p) if p not in _GREEK else "\\" + p for p in parts) or text


def _comp(path: str) -> str:
    return path.rsplit(".", 1)[-1]


_VAR = {"flow": "f", "effort": "e", "output": "y", "state": "x", "input": "u"}
# parameter / variable names that say nothing on their own: use the component's name instead
_GENERIC = {"r", "i", "c", "e", "f", "effort", "flow", "value", "output", "y", "u", "gain", "state"}


def with_sub(base: str, sub: str) -> str:
    """Add a subscript to a LaTeX name, merging with one it already has:
    ``x_{1}`` + ``\\mathrm{plant}`` -> ``x_{1,\\mathrm{plant}}``."""
    m = re.fullmatch(r"(.*)_\{(.*)\}", base)
    if m and m.group(1).count("{") == m.group(1).count("}"):
        return f"{m.group(1)}_{{{m.group(2)},{sub}}}"
    return f"{base}_{{{sub}}}"


def dot(name: str) -> str:
    """Time derivative of a LaTeX name: ``p_{L}`` -> ``\\dot{p}_{L}``."""
    m = re.fullmatch(r"(\\mathrm\{[^{}]*\}|\\?[A-Za-z]+)(_\{.*\})", name)
    if m:
        return f"\\dot{{{m.group(1)}}}{m.group(2)}"
    return f"\\dot{{{name}}}"


def var_name(var: str, path: str) -> str:
    """LaTeX name of variable ``var`` of component ``path``."""
    m = re.fullmatch(r"int(\d+)", var)        # anonymous integrals of imported equations
    base = f"x_{{{m.group(1)}}}" if m else pretty(_VAR.get(var, var))
    return with_sub(base, _sub(_comp(path)))


# ----------------------------------------------------------------------------
# transfer function result


@dataclass
class SymbolicTF:
    input: str
    output: str
    num: sp.Expr            # polynomial in s
    den: sp.Expr            # polynomial in s
    names: dict             # sympy symbol -> LaTeX
    in_tex: str
    out_tex: str

    def expr(self) -> sp.Expr:
        return self.num / self.den

    def poly_latex(self, poly: sp.Expr) -> str:
        """Polynomial in s, highest power first, with collected coefficients."""
        if poly == 0:
            return "0"
        P = sp.Poly(sp.expand(poly), S)
        deg = P.degree()
        terms = []
        for k, c in zip(range(deg, -1, -1), P.all_coeffs()):
            c = _tidy(sp.factor(c))
            if c == 0:
                continue
            sk = "" if k == 0 else ("s" if k == 1 else f"s^{{{k}}}")
            ctex = _latex(c, self.names)
            neg = ctex.startswith("-")
            if neg:
                c, ctex = -c, _latex(-c, self.names)
            if sk:
                if c == 1:
                    body = sk
                else:
                    paren = isinstance(c, sp.Add)
                    body = (f"\\left({ctex}\\right)" if paren else ctex) + " " + sk
            else:
                body = ctex
            terms.append(("- " if neg else "+ ") + body)
        if not terms:
            return "0"
        out = " ".join(terms)
        return out[2:] if out.startswith("+ ") else "-" + out[2:]

    def latex(self, lhs: bool = True) -> str:
        frac = f"\\frac{{{self.poly_latex(self.num)}}}{{{self.poly_latex(self.den)}}}"
        if not lhs:
            return frac
        return f"\\frac{{{self.out_tex}(s)}}{{{self.in_tex}(s)}} = {frac}"

    def text(self) -> str:
        return f"({sp.sstr(sp.collect(sp.expand(self.num), S))}) / ({sp.sstr(sp.collect(sp.expand(self.den), S))})"


class _Printer(LatexPrinter):
    def __init__(self, names):
        super().__init__({"mul_symbol": None, "symbol_names": names})


def _tidy(e):
    """Whole-number floats (from numeric block coefficients) as integers."""
    e = sp.sympify(e)
    fl = {f: sp.Integer(int(f)) for f in e.atoms(sp.Float) if float(f).is_integer()}
    return e.xreplace(fl) if fl else e


def _latex(expr, names) -> str:
    return _Printer(names).doprint(expr)


# ----------------------------------------------------------------------------
# symbolic model


class SymbolicModel:
    """The compiled model's equations in parameter names."""

    def __init__(self, cm: CompiledModel, expand_parameters: bool = True):
        self.cm = cm
        self.expand_parameters = expand_parameters
        self.states = [st.sym for st in cm.states]
        self.inputs = [src.sym for src in cm.sources]
        self.dinputs = [src.dsym for src in cm.sources]
        self.input_names = list(cm.source_names)
        self._param_sub = self._parameter_definitions() if expand_parameters else {}
        self._xdot = None
        self._delta = None
        self.names = self._make_names()

    # -- parameters --------------------------------------------------------------
    def _parameter_definitions(self) -> dict:
        """Parameters defined by an expression of other parameters (e.g. ``R = R_motor``)
        are replaced by that expression, so the result shows the names you typed."""
        pt = self.cm.param_table
        from . import expr as ex
        sub = {}
        for key in pt.order:
            ent = pt.entries[key]
            text = self.cm.overrides.get(key, ent["text"])
            try:
                float(text)
                continue
            except (TypeError, ValueError):
                pass
            try:
                e = ex.parse(text, pt.scope_symbols(ent["scope"]))
            except Exception:  # noqa: BLE001 - keep the parameter as a symbol
                continue
            if not isinstance(e, sp.Basic) or T in e.free_symbols:
                continue
            sub[pt.symbol(key)] = e
        # resolve chains (a = b, b = c)
        for _ in range(len(sub) + 1):
            changed = False
            for k, v in list(sub.items()):
                nv = v.xreplace(sub)
                if nv != v:
                    sub[k] = nv
                    changed = True
            if not changed:
                break
        return sub

    def _expand(self, e):
        e = sp.sympify(e)
        if self._param_sub:
            e = e.xreplace(self._param_sub)
        return e

    def parameter_symbols(self) -> list:
        pt = self.cm.param_table
        return [pt.symbol(k) for k in pt.order]

    # -- names -------------------------------------------------------------------
    def _make_names(self) -> dict:
        cm = self.cm
        pt = cm.param_table
        cands: dict = {}      # symbol -> list of candidate LaTeX names, best first
        # parameters
        per_owner: dict = {}
        for key in pt.order:
            ent = pt.entries[key]
            if ent["name"].endswith("_initial"):
                continue
            per_owner.setdefault(ent["owner"], []).append(key)
        for key in pt.order:
            ent = pt.entries[key]
            sym = pt.symbol(key)
            pname, owner = ent["name"], ent["owner"]
            if owner is None:                      # global parameter
                cands[sym] = [pretty(pname), "\\mathrm{" + key.replace("_", "\\_") + "}"]
                continue
            comp = _comp(owner)
            single = len(per_owner.get(owner, [])) == 1 and not pname.endswith("_initial")
            lst = []
            if single and pname in _GENERIC:
                lst.append(pretty(comp))
            lst.append(pretty(pname))
            if single:
                lst.append(pretty(comp))
            lst.append(with_sub(pretty(pname), _sub(comp)))
            lst.append(with_sub(pretty(pname), _sub(owner)))
            cands[sym] = lst
        # states, inputs
        for st in cm.states:
            path, var = st.path, st.sym.name.rsplit(".", 1)[-1]
            comp = _comp(path)
            cands[st.sym] = [var_name(var, comp), var_name(var, path.replace(".", "_")),
                             "\\mathrm{" + st.sym.name.replace("_", "\\_") + "}"]
        for src in cm.sources:
            comp = _comp(src.path)
            var = src.sym.name.rsplit(".", 1)[-1]
            if var in _GENERIC:
                base = [pretty(comp), var_name(var, comp)]
            else:
                base = [pretty(var), var_name(var, comp), pretty(comp)]
            base.append(with_sub(pretty(_VAR.get(var, var)), _sub(src.path)))
            cands[src.sym] = base
        # choose unique names, in a stable order: inputs and states first
        order = list(self.inputs) + list(self.states) + [s for s in cands if s not in self.inputs
                                                         and s not in self.states]
        used: dict = {}
        names = {}
        taken = set()
        for sym in order:
            for c in cands[sym]:
                if c not in taken:
                    names[sym] = c
                    taken.add(c)
                    break
            else:
                names[sym] = "\\mathrm{" + sym.name.replace("_", "\\_") + "}"
            used[sym] = names[sym]
        for sym, dsym in zip(self.inputs, self.dinputs):
            names[dsym] = dot(names[sym])
        names[S] = "s"
        names[T] = "t"
        return names

    def name_of(self, var: str) -> str:
        """LaTeX name of a model variable (state, input, or other variable)."""
        for sym in self.names:
            if getattr(sym, "name", None) == var:
                return self.names[sym]
        m = re.fullmatch(r"(\w+)\[(.+)\]", var)          # iconic node variables: omega[Motor.p2.inner]
        if m:
            where = re.sub(r"\.(inner|outer)$", "", m.group(2))
            return with_sub(pretty(m.group(1)), _sub(where))
        if "." in var:
            path, v = var.rsplit(".", 1)
            inst = self.cm.c.insts.get(path)
            if inst is not None:
                outs = [p.name for p in inst.ports.values() if p.kind == "out"]
                cname = pretty(_comp(path))
                if outs == [v] and cname not in self.names.values():
                    return cname
            return var_name(v, path)
        return pretty(var.replace(":", "_"))

    def legend(self, exprs=None) -> list[tuple[str, str, str]]:
        """(LaTeX name, model name, kind) for the symbols in ``exprs`` (default: the
        state equations)."""
        if exprs is None:
            exprs = self.state_derivatives()
        used = set()
        for e in exprs:
            used |= {s.name for s in sp.sympify(e).free_symbols}
        out = []
        for sym in self.inputs:
            if sym.name in used:
                out.append((self.names[sym], sym.name, "input"))
        for sym in self.states:
            out.append((self.names[sym], sym.name, "state"))
        pt = self.cm.param_table
        vals = self.cm.param_values_default
        inputs = {s.name for s in self.inputs}
        for key in pt.order:
            sym = pt.symbol(key)
            if key in used and key not in inputs and sym in self.names:
                out.append((self.names[sym], key, f"parameter = {vals.get(key, float('nan')):g}"))
        return out

    # -- equations ---------------------------------------------------------------
    def _full(self, e):
        cm = self.cm
        return cm._full_sub(e, cm.assignments, cm._assign_idx)

    def _check_continuous(self, exprs):
        douts = {s for b in self.cm.dblocks for s in b.outs}
        for e in exprs:
            if e.free_symbols & douts:
                raise SymbolicError("the model has discrete (sampled) blocks; symbolic equations "
                                    "cover continuous models only")

    def state_derivatives(self) -> list:
        """ẋ = f(x, u, u̇) for every state, with derivative unknowns (differentiators,
        dependent storage elements) resolved."""
        if self._xdot is not None:
            return self._xdot
        cm = self.cm
        f = [self._full(st.der) for st in cm.states]
        targets = list(cm.targets_full)
        self._check_continuous(f + targets)
        dl = list(cm.dl_syms)
        xd = [sp.Symbol(f"__xdot{i}") for i in range(len(self.states))]
        if dl:
            # delta_i = d/dt target_i(x, u) = grad_x(target)·xdot + d target/du · udot
            delta = []
            for tg in targets:
                d = sum((sp.diff(tg, x) * v for x, v in zip(self.states, xd)), sp.Integer(0))
                d += sum((sp.diff(tg, u) * du for u, du in zip(self.inputs, self.dinputs)), sp.Integer(0))
                d += sp.diff(tg, T)
                delta.append(d)
            dsub = dict(zip(dl, delta))
            eqs = [sp.Eq(v, fi.xreplace(dsub)) for v, fi in zip(xd, f)]
            if xd:
                try:
                    sol = sp.solve(eqs, xd, dict=True)
                except Exception as err:  # noqa: BLE001
                    raise SymbolicError(f"could not solve for the state derivatives: {err}") from None
                if not sol:
                    raise SymbolicError("could not solve for the state derivatives")
                sol = sol[0]
            else:
                sol = {}
            f = [sp.simplify(sol.get(v, v)) for v in xd]
            self._delta = {d: sp.simplify(e.xreplace(sol)) for d, e in dsub.items()}
        else:
            self._delta = {}
        self._xdot = [self._expand(e) for e in f]
        return self._xdot

    def output_expr(self, name: str):
        """A model variable as an expression of states, inputs and parameters."""
        cm = self.cm
        if name not in cm.observables:
            raise SymbolicError(f"unknown variable '{name}'")
        e = self._full(cm.observables[name])
        self.state_derivatives()
        if self._delta:
            e = e.xreplace(self._delta)
        self._check_continuous([e])
        return self._expand(e)

    def rhs_latex(self, fx) -> str:
        """Right-hand side as coefficient × variable terms in the order of the states,
        then the inputs, then anything nonlinear: -\\frac{R}{L} p_{L} + u."""
        vars_ = list(self.states) + list(self.inputs) + list(self.dinputs)
        rest = sp.expand(_tidy(fx))
        terms = []
        for v in vars_:
            c = rest.coeff(v, 1)
            if c == 0 or c.has(*vars_):
                continue
            terms.append((sp.factor(c), v))
            rest = sp.expand(rest - c * v)
        parts = []
        for c, v in terms:
            neg = c.could_extract_minus_sign()
            a = -c if neg else c
            vt = self.names.get(v, sp.latex(v))
            if a == 1:
                body = vt
            else:
                at = _latex(a, self.names)
                body = (f"\\left({at}\\right) " if isinstance(a, sp.Add) else at + " ") + vt
            parts.append(("-", body) if neg else ("+", body))
        if rest != 0:
            neg = rest.could_extract_minus_sign()
            rt = _latex(-rest if neg else rest, self.names)
            parts.append(("-", rt) if neg else ("+", rt))
        if not parts:
            return "0"
        out = " ".join(f"{sg} {b}" for sg, b in parts)
        return out[2:] if out.startswith("+ ") else "-" + out[1:]

    def equations_latex(self, environment: str = "align*") -> str:
        """The state equations as a LaTeX block."""
        f = self.state_derivatives()
        lines = []
        for x, fx in zip(self.states, f):
            lines.append(f"  {dot(self.names[x])} &= {self.rhs_latex(fx)}")
        if not lines:
            return "% the model has no states"
        return f"\\begin{{{environment}}}\n" + " \\\\\n".join(lines) + f"\n\\end{{{environment}}}"

    def equation_lines(self) -> list[str]:
        """One LaTeX equation per state (for previews)."""
        f = self.state_derivatives()
        out = []
        for x, fx in zip(self.states, f):
            out.append(f"{dot(self.names[x])} = {self.rhs_latex(fx)}")
        return out

    # -- linear forms --------------------------------------------------------------
    def _linear_check(self, M, what):
        bad = set(self.states) | set(self.inputs) | set(self.dinputs) | {T}
        if any(M.has(b) for b in bad):
            raise SymbolicError(f"the model is nonlinear ({what} depends on the states or inputs); "
                                "the numeric transfer function linearizes it around an operating point")

    def state_space(self, inputs=None, outputs=None):
        """Symbolic A, B, C, D (and E, F for input derivatives: ẋ = Ax + Bu + E u̇,
        y = Cx + Du + F u̇). Raises SymbolicError for a nonlinear model."""
        f = sp.Matrix(self.state_derivatives())
        x = sp.Matrix(self.states)
        u_syms = [self.inputs[self.input_names.index(n)] for n in (inputs or self.input_names)]
        du_syms = [self.dinputs[self.input_names.index(n)] for n in (inputs or self.input_names)]
        u, du = sp.Matrix(u_syms), sp.Matrix(du_syms)
        n = len(self.states)
        A = f.jacobian(x) if n else sp.zeros(0, 0)
        B = f.jacobian(u) if n and u_syms else sp.zeros(n, len(u_syms))
        E = f.jacobian(du) if n and u_syms else sp.zeros(n, len(u_syms))
        ys = sp.Matrix([self.output_expr(o) for o in (outputs or [])])
        C = ys.jacobian(x) if len(ys) and n else sp.zeros(len(ys), n)
        D = ys.jacobian(u) if len(ys) and u_syms else sp.zeros(len(ys), len(u_syms))
        F = ys.jacobian(du) if len(ys) and u_syms else sp.zeros(len(ys), len(u_syms))
        for M, w in ((A, "A"), (B, "B"), (C, "C"), (D, "D"), (E, "E"), (F, "F")):
            self._linear_check(M, w)
        return A, B, C, D, E, F

    def transfer_function(self, inp: str, out: str) -> SymbolicTF:
        """Transfer function from input ``inp`` (a source name) to variable ``out``."""
        if inp not in self.input_names:
            raise SymbolicError(f"'{inp}' is not an input of the model")
        A, B, C, D, E, F = self.state_space([inp], [out])
        n = A.shape[0]
        if n:
            # c (sI - A)^-1 b = det(M + b c) / det(M) - 1 (division-free determinants)
            M = S * sp.eye(n) - A
            b = B + S * E
            dM = M.det(method="berkowitz")
            dMb = (M + b * C).det(method="berkowitz")
            G = (sp.expand(dMb) - sp.expand(dM)) / sp.expand(dM) + D[0, 0] + S * F[0, 0]
        else:
            G = D[0, 0] + S * F[0, 0]
        G = sp.cancel(sp.together(G))
        num, den = sp.fraction(G)
        num, den = sp.expand(num), sp.expand(den)
        if den == 0:
            raise SymbolicError("the transfer function has a zero denominator")
        # sign convention: positive leading denominator coefficient
        lead = sp.Poly(den, S).LC()
        if lead.could_extract_minus_sign():
            num, den = -num, -den
        return SymbolicTF(inp, out, num, den, self.names,
                          self.names[self.inputs[self.input_names.index(inp)]], self.name_of(out))

    def state_space_latex(self, inputs=None, outputs=None) -> str:
        A, B, C, D, E, F = self.state_space(inputs, outputs)

        def mat(M):
            if M.shape[0] == 0 or M.shape[1] == 0:
                return "[\\,]"
            rows = [" & ".join(_latex(_tidy(sp.simplify(M[i, j])), self.names) for j in range(M.shape[1]))
                    for i in range(M.shape[0])]
            return "\\begin{bmatrix} " + " \\\\ ".join(rows) + " \\end{bmatrix}"

        x = "\\begin{bmatrix} " + " \\\\ ".join(self.names[s] for s in self.states) + " \\end{bmatrix}"
        us = [self.inputs[self.input_names.index(n)] for n in (inputs or self.input_names)]
        u = "\\begin{bmatrix} " + " \\\\ ".join(self.names[s] for s in us) + " \\end{bmatrix}"
        dx = "\\begin{bmatrix} " + " \\\\ ".join(dot(self.names[s]) for s in self.states) + \
            " \\end{bmatrix}"
        lines = [f"  {dx} &= {mat(A)} {x} + {mat(B)} {u}"]
        if any(e != 0 for e in E):
            lines[0] += f" + {mat(E)} \\dot{{u}}"
        if outputs:
            y = "\\begin{bmatrix} " + " \\\\ ".join(self.name_of(o) for o in outputs) + " \\end{bmatrix}"
            line = f"  {y} &= {mat(C)} {x} + {mat(D)} {u}"
            if any(e != 0 for e in F):
                line += f" + {mat(F)} \\dot{{u}}"
            lines.append(line)
        return "\\begin{align*}\n" + " \\\\\n".join(lines) + "\n\\end{align*}"

    def matrix_entries(self, inputs=None, outputs=None) -> list:
        """[(name, rows of LaTeX entries)] for x, A, B (and C, D with outputs), for previews."""
        A, B, C, D, E, F = self.state_space(inputs, outputs)
        us = [self.inputs[self.input_names.index(n)] for n in (inputs or self.input_names)]

        def rows(M):
            return [[_latex(_tidy(sp.simplify(M[i, j])), self.names) for j in range(M.shape[1])]
                    for i in range(M.shape[0])]
        out = [("x", [[self.names[s]] for s in self.states]), ("u", [[self.names[s]] for s in us]),
               ("A", rows(A)), ("B", rows(B))]
        if any(e != 0 for e in E):
            out.append(("E", rows(E)))
        if outputs:
            out += [("y", [[self.name_of(o)] for o in outputs]), ("C", rows(C)), ("D", rows(D))]
            if any(e != 0 for e in F):
                out.append(("F", rows(F)))
        return out

    def legend_latex(self, exprs=None) -> str:
        """The symbol legend as LaTeX comments (pasted along with the equations)."""
        return "\n".join(f"% ${tex}$: {name} ({kind})" for tex, name, kind in self.legend(exprs))


def document(body: str) -> str:
    """A complete, compilable LaTeX document around ``body``."""
    return ("\\documentclass{article}\n\\usepackage{amsmath}\n\\begin{document}\n\n" + body +
            "\n\n\\end{document}\n")
