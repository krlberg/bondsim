"""Turn a project into a set of solved equations and fast simulation code.

Steps
1. *Flatten*: expand submodels (active implementation), collect instances and
   connections, build bonds, iconic nodes and signal nets.
2. *Generate*: every component writes its equations through GenContext.
3. *Structure*: match every equation to the unknown it computes.  When the
   storage elements are not all independent (derivative causality, e.g. a motor
   inertia rigidly geared to a wheel inertia) the dependent storages are found
   automatically and their states are eliminated.
4. *Solve*: equations are sorted into blocks (algebraic loops are solved
   together) and solved symbolically with sympy.
5. *Code*: the solution is printed as Python code (and can be printed as C).

The state derivatives may depend on "derivative unknowns" (outputs of
Differentiator blocks and efforts of storages in derivative causality).  Those
satisfy  delta = G(x) * xdot + c(x, t)  and are resolved by a small linear solve
at run time.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from sympy.printing.pycode import PythonCodePrinter

from . import expr as ex
from . import library as lib
from . import model as mdl

sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))


class CompileError(Exception):
    def __init__(self, msg, path=None):
        super().__init__(msg)
        self.msg = msg
        self.path = path

    def __str__(self):
        return f"{self.path}: {self.msg}" if self.path else self.msg


# ----------------------------------------------------------------------------
# parameters


class ParamTable:
    """All real-valued parameters with their (possibly symbolic) definitions."""

    def __init__(self):
        self.entries: dict[str, dict] = {}
        self.order: list[str] = []
        self._sym: dict[str, sp.Symbol] = {}

    def add(self, key, text, scope_keys, unit="", desc="", owner=None, name=None, editable=True):
        self.entries[key] = dict(text=str(text), scope=dict(scope_keys), unit=unit, desc=desc,
                                 owner=owner, name=name or key.rsplit(".", 1)[-1], editable=editable)
        if key not in self.order:
            self.order.append(key)

    def symbol(self, key) -> sp.Symbol:
        s = self._sym.get(key)
        if s is None:
            s = sp.Symbol(key, real=True)
            self._sym[key] = s
        return s

    def scope_symbols(self, scope_keys: dict) -> dict:
        return {n: self.symbol(k) for n, k in scope_keys.items()}

    def evaluate(self, overrides: dict | None = None) -> dict[str, float]:
        overrides = overrides or {}
        vals: dict[str, float] = {}
        visiting: set[str] = set()

        def ev(key):
            if key in vals:
                return vals[key]
            if key in visiting:
                raise CompileError(f"parameter '{key}' depends on itself")
            visiting.add(key)
            ent = self.entries[key]
            text = overrides.get(key, ent["text"])
            if isinstance(text, (int, float, np.floating)):
                v = float(text)
            else:
                try:
                    v = float(text)
                except ValueError:
                    try:
                        e = ex.parse(text, self.scope_symbols(ent["scope"]))
                    except ex.ExprError as err:
                        raise CompileError(f"parameter {ent['name']}: {err}", ent["owner"]) from None
                    if ex.T in e.free_symbols:
                        raise CompileError(f"parameter {ent['name']} may not depend on time t", ent["owner"])
                    sub = {s: ev(s.name) for s in e.free_symbols if s.name in self.entries}
                    try:
                        v = float(e.subs(sub).evalf())
                    except TypeError:
                        raise CompileError(f"parameter {ent['name']} = '{text}' is not a number",
                                           ent["owner"]) from None
            visiting.discard(key)
            vals[key] = v
            return v

        for k in self.order:
            ev(k)
        return vals


# ----------------------------------------------------------------------------
# flattened model


@dataclass
class Inst:
    path: str
    comp: mdl.Component
    ctype: lib.CompType
    ports: dict
    scope_keys: dict            # name -> parameter key visible from this instance


@dataclass
class Bond:
    tail: tuple
    head: tuple
    e: sp.Symbol
    f: sp.Symbol


@dataclass
class State:
    sym: sp.Symbol
    init: sp.Expr
    der: sp.Expr
    storage: bool
    path: str
    demoted: bool = False
    eps: sp.Symbol | None = None


@dataclass
class Source:
    sym: sp.Symbol
    dsym: sp.Symbol
    expr: sp.Expr | None
    fn: object
    dfn: object
    path: str
    name: str
    external: bool = False      # unconnected submodel input (an input of exported code)


@dataclass
class DBlock:
    path: str
    kind: str
    inputs: list
    outs: list
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    x0: np.ndarray
    ts: float | None          # None = global discrete sample time from the run settings


@dataclass
class Node:
    domain: str
    across: sp.Symbol | None = None
    throughs: list = field(default_factory=list)
    name: str = ""


ACROSS = {"electric": ("v", "i"), "rotation": ("omega", "T"), "translation": ("v", "F")}


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


class GenContext:
    """API handed to component equation generators (see library.py)."""

    def __init__(self, comp: "Compiler", inst: Inst):
        self.C = comp
        self.inst = inst
        self.path = inst.path
        self._nderiv = 0
        self._local = {}

    # -- errors / misc
    def error(self, msg):
        raise CompileError(msg, self.path)

    def port_defs(self):
        return list(self.inst.ports.values())

    def resolve_path(self, p):
        if os.path.isabs(p) or not self.C.project.path:
            return p
        return os.path.join(os.path.dirname(self.C.project.path), p)

    # -- parameters
    def _key(self, name):
        return f"{self.path}.{name}"

    def P(self, name):
        key = self._key(name)
        if key not in self.C.params.entries:
            self.error(f"no real parameter '{name}'")
        return self.C.params.symbol(key)

    def Pstr(self, name) -> str:
        if name in self.inst.comp.params:
            return str(self.inst.comp.params[name])
        for pd in self.inst.ctype.params:
            if pd.name == name:
                return pd.default
        self.error(f"no parameter '{name}'")

    def scope(self):
        s = self.C.params.scope_symbols(self.inst.scope_keys)
        s.update(self._local)
        return s

    def Pval(self, name) -> float:
        key = self._key(name)
        if key in self.C.params.entries:
            self.C.structural.add(key)
            return self.C.pvals[key]
        txt = self.Pstr(name)
        try:
            return float(txt)
        except ValueError:
            return self.numeric(self.parse(txt))

    def numeric(self, e) -> float:
        # parameters used numerically are built into the model: changing them needs a recompile
        sub = {}
        for s in getattr(e, "free_symbols", ()):
            if s.name in self.C.pvals:
                sub[s] = self.C.pvals[s.name]
                self.C.structural.add(s.name)
        try:
            return float(sp.sympify(e).subs(sub).evalf())
        except TypeError:
            self.error(f"'{e}' is not a number")

    def parse(self, text, extra=None):
        scope = self.scope()
        if extra:
            scope.update(extra)
        try:
            return ex.parse(text, scope)
        except ex.ExprError as err:
            self.error(str(err))

    def Pmatrix(self, name) -> sp.Matrix:
        try:
            return ex.parse_matrix(self.Pstr(name), self.scope())
        except ex.ExprError as err:
            self.error(f"{name}: {err}")

    def Pvector(self, name) -> list:
        m = self.Pmatrix(name)
        if m.shape[0] > 1 and m.shape[1] > 1:
            self.error(f"{name} must be a vector")
        return list(m)

    def local_param(self, name, text, scope):
        key = self._key(name)
        # a value set in a parameter table (stored on the component) overrides the code's value
        if name in self.inst.comp.params and name not in {pd.name for pd in self.inst.ctype.params}:
            text = str(self.inst.comp.params[name])
        keys = dict(self.inst.scope_keys)
        keys.update({n: f"{self.path}.{n}" for n in self._local})
        self.C.params.add(key, text, keys, owner=self.path, name=name, editable=True)
        self.C.pvals.update(self.C.params.evaluate(self.C.overrides))
        s = self.C.params.symbol(key)
        self._local[name] = s
        return s

    # -- signals
    def connected(self, port) -> bool:
        return self.C.is_connected(self.path, port)

    def inp(self, port):
        return self.C.input_expr(self.path, port)

    def out(self, port, expr):
        self.C.define_output(self.path, port, expr)
        return self.C.out_symbol(self.path, port)

    def out_implicit(self, port):
        s = self.C.out_symbol(self.path, port)
        self.C.add_unknown(s, self.path)
        self.C.observe(f"{self.path}.{port}", s)
        return s

    # -- variables and equations
    def sym(self, name):
        return sp.Symbol(f"{self.path}.{name}")

    def var(self, name):
        s = self.sym(name)
        self.C.add_unknown(s, self.path)
        self.C.observe(s.name, s)
        return s

    def eq(self, lhs, rhs=0):
        self.C.add_eq(sp.sympify(lhs) - sp.sympify(rhs), self.path)

    def state(self, name, init, der, storage=False):
        s = self.sym(name)
        self.C.states.append(State(s, sp.sympify(init), sp.sympify(der), storage, self.path))
        self.C.observe(s.name, s)
        return s

    def deriv(self, target):
        self._nderiv += 1
        s = sp.Symbol(f"{self.path}.ddt{self._nderiv if self._nderiv > 1 else ''}")
        self.C.derivs.append((s, sp.sympify(target), self.path))
        return s

    def source(self, name, expr=None, fn=None, dfn=None, external=False):
        s = sp.Symbol(f"{self.path}.{name}")
        ds = sp.Symbol(f"d({self.path}.{name})/dt")
        self.C.sources.append(Source(s, ds, None if expr is None else sp.sympify(expr), fn, dfn,
                                     self.path, name, external))
        self.C.observe(s.name, s)
        return s

    def discrete_block(self, kind, inputs, n_out, A, B, C, D, x0=None):
        def num(M):
            if M.shape == (0, 0) or 0 in M.shape:
                return np.zeros(M.shape)
            return np.array([[self.numeric(v) for v in row] for row in M.tolist()], dtype=float)
        A, B, C, D = num(sp.Matrix(A)), num(sp.Matrix(B)), num(sp.Matrix(C)), num(sp.Matrix(D))
        ts_txt = self.Pstr("sample_time").strip().lower() if any(
            p.name == "sample_time" for p in self.inst.ctype.params) else "global"
        ts = None if ts_txt in ("global", "") else self.numeric(self.parse(ts_txt))
        if ts is not None and ts <= 0:
            self.error("sample time must be positive")
        outs = [sp.Symbol(f"{self.path}.y{k + 1}" if n_out > 1 else f"{self.path}.y") for k in range(n_out)]
        n = A.shape[0]
        x0 = np.zeros(n) if x0 is None else np.array([float(v) for v in x0], dtype=float)
        if len(x0) != n:
            self.error(f"initial state must have {n} values")
        self.C.dblocks.append(DBlock(self.path, kind, [sp.sympify(i) for i in inputs], outs, A, B, C, D, x0, ts))
        for s in outs:
            self.C.observe(s.name, s)
        return outs

    def observe(self, name, expr):
        self.C.observe(f"{self.path}.{name}", sp.sympify(expr))

    # -- power ports
    def bond(self, port):
        bl = self.C.port_bonds.get((self.path, port), [])
        if not bl:
            self.error(f"port '{port}' has no bond")
        if len(bl) > 1:
            self.error(f"port '{port}' has more than one bond (use a junction)")
        b = self.C.bonds[bl[0]]
        return (b.e, b.f) if b.head == (self.path, port) else (b.e, -b.f)

    def bonds(self, port):
        out = []
        for i in self.C.port_bonds.get((self.path, port), []):
            b = self.C.bonds[i]
            out.append((b.e, b.f, 1 if b.head == (self.path, port) else -1))
        return out

    def term(self, port):
        return self.C.terminal(self.path, port)


class _Printer(PythonCodePrinter):
    def _print_Heaviside(self, e):
        a = self._print(e.args[0])
        h0 = self._print(e.args[1]) if len(e.args) > 1 else "0.5"
        return f"(1.0 if ({a}) > 0 else ({h0} if ({a}) == 0 else 0.0))"

    def _print_DiracDelta(self, e):
        return "0.0"

    def _print_sign(self, e):
        return f"_sign({self._print(e.args[0])})"

    def _print_Symbol(self, e):
        return e.name

    def _print_Rational(self, e):
        return f"({e.p}/{e.q})"

    def _print_BooleanTrue(self, e):
        return "True"

    def _print_BooleanFalse(self, e):
        return "False"

    def _print_ceiling(self, e):
        return f"math.ceil({self._print(e.args[0])})"


_PRINTER = _Printer({"fully_qualified_modules": True, "standard": "python3"})



def resolve_end(diagram, prefix, end):
    """Flattened (path, port) of a connection end in ``diagram`` (``prefix`` = its path + '.')."""
    comp = diagram.components.get(end[0])
    if comp is None:
        return None
    if comp.is_submodel:
        inner = comp.active_diagram()
        pc = inner.by_name(end[1])
        if pc is None or pc.type not in lib.INTERFACE_TYPES:
            raise CompileError(f"submodel has no port '{end[1]}' in implementation '{comp.active}'",
                               prefix + comp.name)
        return (f"{prefix}{comp.name}.{pc.name}", "outer")
    return (prefix + comp.name, end[1])


class Compiler:
    def __init__(self, project: mdl.Project, overrides: dict | None = None, settings: dict | None = None):
        self.project = project
        self.overrides = dict(overrides or {})
        self.settings = dict(mdl.settings_of(project))
        if settings:
            self.settings.update(settings)
        self.params = ParamTable()
        self.pvals: dict[str, float] = {}
        self.insts: dict[str, Inst] = {}
        self.flat_conns: list = []
        self.drivers: dict = {}
        self.bonds: list[Bond] = []
        self.port_bonds: dict = {}
        self.uf = _UF()
        self.term_domain: dict = {}
        self.nodes: dict = {}
        self.term_through: dict = {}
        self.unknowns: dict = {}
        self.eqs: list = []
        self.states: list[State] = []
        self.derivs: list = []
        self.sources: list[Source] = []
        self.dblocks: list[DBlock] = []
        self.observables: dict = {}
        self.alias: dict = {}
        self.warnings: list[str] = []
        self.structural: set[str] = set()   # parameter keys whose value was built in numerically

    # ----------------------------------------------------------------- flatten
    def flatten(self):
        for g in self.project.globals:
            name = str(g.get("name", "")).strip()
            if not name:
                continue
            if name == "t":
                raise CompileError("a global parameter cannot be called 't'")
            self.params.add(name, g.get("value", "0"), {}, g.get("unit", ""), g.get("desc", ""),
                            None, name)
        gscope = {str(g["name"]).strip(): str(g["name"]).strip() for g in self.project.globals
                  if str(g.get("name", "")).strip()}
        self._walk(self.project.main, "", gscope)
        self.pvals = self.params.evaluate(self.overrides)

    def _walk(self, diagram: mdl.Diagram, prefix: str, scope_keys: dict):
        for c in diagram.components.values():
            path = prefix + c.name
            if c.is_submodel:
                sub_scope = dict(scope_keys)
                for pname, ptxt in c.params.items():
                    key = f"{path}.{pname}"
                    meta = c.param_meta.get(pname, {})
                    self.params.add(key, ptxt, scope_keys, meta.get("unit", ""), meta.get("desc", ""),
                                    path, pname)
                    sub_scope[pname] = key
                if c.active not in (c.implementations or {}):
                    raise CompileError(f"active implementation '{c.active}' does not exist", path)
                self._walk(c.active_diagram(), path + ".", sub_scope)
                continue
            try:
                ct = lib.get(c.type)
            except KeyError as err:
                raise CompileError(str(err), path) from None
            ports = {p.name: p for p in ct.port_defs(c.params)}
            own = {pd.name: f"{path}.{pd.name}" for pd in ct.params if pd.kind == "real"}
            inst_scope = dict(scope_keys)
            inst_scope.update(own)
            for pd in ct.params:
                if pd.kind != "real":
                    continue
                txt = c.params.get(pd.name, pd.default)
                self.params.add(f"{path}.{pd.name}", txt, inst_scope, pd.unit, pd.desc, path, pd.name)
            self.insts[path] = Inst(path, c, ct, ports, inst_scope)
        for cn in diagram.connections:
            a = self._resolve_end(diagram, prefix, cn.src)
            b = self._resolve_end(diagram, prefix, cn.dst)
            if a is None or b is None:
                self.warnings.append(f"ignored a connection to a missing port in '{prefix[:-1] or 'main'}'")
                continue
            self.flat_conns.append((a, b))

    def _resolve_end(self, diagram, prefix, end):
        return resolve_end(diagram, prefix, end)

    def analyze(self):
        """Structure only (no symbolic solution): flattened equations and their matching."""
        self.flatten()
        self.build_nets()
        self.generate()
        solver = Solver(self)
        eqs, unknowns, _inc, match_e, _demoted = solver.structure()
        return solver.strokes(eqs, unknowns, match_e)


    def build_nets(self):
        for a, b in self.flat_conns:
            ia, ib = self.insts.get(a[0]), self.insts.get(b[0])
            if ia is None or ib is None:
                continue
            pa, pb = ia.ports.get(a[1]), ib.ports.get(b[1])
            if pa is None or pb is None:
                raise CompileError(f"unknown port in connection {a[0]}.{a[1]} - {b[0]}.{b[1]}")
            if pa.kind == "out" and pb.kind == "in":
                if b in self.drivers:
                    raise CompileError(f"input '{b[1]}' has more than one signal", b[0])
                self.drivers[b] = a
            elif pa.kind == "in" and pb.kind == "out":
                if a in self.drivers:
                    raise CompileError(f"input '{a[1]}' has more than one signal", a[0])
                self.drivers[a] = b
            elif pa.kind in ("bond", "junction") and pb.kind in ("bond", "junction"):
                self._add_bond(a, b)
            elif pa.kind == "term" and pb.kind == "term":
                if pa.domain != pb.domain:
                    raise CompileError(f"cannot connect {pa.domain} to {pb.domain}", a[0])
                self.uf.union(a, b)
                self.term_domain[a] = pa.domain
                self.term_domain[b] = pb.domain
            else:
                raise CompileError(f"incompatible ports {a[0]}.{a[1]} and {b[0]}.{b[1]}")

    def _add_bond(self, tail, head):
        def label(end):
            inst = self.insts[end[0]]
            if inst.ctype.key in ("Zero", "One") or inst.ctype.key in lib.INTERFACE_TYPES:
                return None
            nb = sum(1 for p in inst.ports.values() if p.kind == "bond")
            return end[0] if nb == 1 else f"{end[0]}.{end[1]}"
        lab = label(head) or label(tail) or f"{tail[0]}->{head[0]}"
        base, k = lab, 1
        used = {b.e.name[2:] for b in self.bonds}
        while lab in used:
            k += 1
            lab = f"{base}#{k}"
        e, f = sp.Symbol(f"e:{lab}"), sp.Symbol(f"f:{lab}")
        idx = len(self.bonds)
        self.bonds.append(Bond(tail, head, e, f))
        self.port_bonds.setdefault(tail, []).append(idx)
        self.port_bonds.setdefault(head, []).append(idx)
        self.add_unknown(e, head[0])
        self.add_unknown(f, head[0])
        self.observe(e.name, e)
        self.observe(f.name, f)

    # ------------------------------------------------------------ gen helpers
    def is_connected(self, path, port):
        key = (path, port)
        if key in self.drivers or key in self.port_bonds:
            return True
        if key in self.term_domain:
            return True
        for d in self.drivers.values():
            if d == key:
                return True
        return False

    def out_symbol(self, path, port):
        return sp.Symbol(f"{path}.{port}")

    def input_expr(self, path, port):
        drv = self.drivers.get((path, port))
        if drv is None:
            pd = self.insts[path].ports.get(port)
            if pd is not None and pd.optional:
                return sp.Integer(0)
            raise CompileError(f"input '{port}' is not connected", path)
        return self.out_symbol(*drv)

    def define_output(self, path, port, expr):
        s = self.out_symbol(path, port)
        expr = sp.sympify(expr)
        if isinstance(expr, sp.Symbol):
            if expr != s:          # same symbol: already defined (e.g. a source output)
                self.alias[s] = expr
        else:
            self.add_unknown(s, path)
            self.add_eq(s - expr, path)
        self.observe(s.name, s)

    def add_unknown(self, s, path):
        self.unknowns.setdefault(s, path)

    def add_eq(self, e, path):
        e = sp.sympify(e)
        if e == 0:
            return
        self.eqs.append((e, path))

    def observe(self, name, expr):
        self.observables[name] = expr

    def terminal(self, path, port):
        key = (path, port)
        inst = self.insts[path]
        pd = inst.ports.get(port)
        if pd is None or pd.kind != "term":
            raise CompileError(f"'{port}' is not a terminal", path)
        if key in self.term_through:
            root = self.uf.find(key)
            return self.nodes[root].across, self.term_through[key]
        root = self.uf.find(key)
        node = self.nodes.get(root)
        a_name, t_name = ACROSS[pd.domain]
        if node is None:
            node = Node(pd.domain, sp.Symbol(f"{a_name}[{path}.{port}]"), [], f"{path}.{port}")
            self.nodes[root] = node
            self.add_unknown(node.across, path)
            self.observe(node.across.name, node.across)
        th = sp.Symbol(f"{path}.{port}.{t_name}")
        self.term_through[key] = th
        node.throughs.append(th)
        self.add_unknown(th, path)
        return node.across, th

    # --------------------------------------------------------------- generate
    def generate(self):
        for path, inst in self.insts.items():
            ctx = GenContext(self, inst)
            try:
                inst.ctype.gen(ctx)
            except CompileError:
                raise
            except ex.ExprError as err:
                raise CompileError(str(err), path) from None
            except Exception as err:  # bug in a component or odd input
                raise CompileError(f"{type(err).__name__}: {err}", path) from None
        # make sure every connected terminal takes part in its node
        for key, dom in self.term_domain.items():
            if key not in self.term_through and key[0] in self.insts:
                pd = self.insts[key[0]].ports.get(key[1])
                if pd is not None and pd.kind == "term":
                    self.terminal(*key)
        if any(n.domain == "electric" for n in self.nodes.values()) and \
                not any(i.ctype.key == "Ground" or (i.ctype.key == "Sidops" and "ground" in
                        str(i.comp.params.get("type", "")).lower()) for i in self.insts.values()):
            raise CompileError("the electric circuit needs a Ground (reference potential)")
        for root, node in self.nodes.items():
            if node.throughs:
                self.add_eq(sum(node.throughs), node.name.rsplit(".", 1)[0])
        self._resolve_aliases()

    def _resolve_aliases(self):
        full = {}
        for k in self.alias:
            v, seen = self.alias[k], {k}
            while isinstance(v, sp.Symbol) and v in self.alias:
                if v in seen:
                    raise CompileError(f"signal loop without any block: {k}")
                seen.add(v)
                v = self.alias[v]
            full[k] = v
        self.alias = full
        if not full:
            return
        sub = lambda e: sp.sympify(e).xreplace(full)  # noqa: E731
        self.eqs = [(sub(e), p) for e, p in self.eqs]
        self.eqs = [(e, p) for e, p in self.eqs if e != 0]
        for st in self.states:
            st.der = sub(st.der)
            st.init = sub(st.init)
        self.derivs = [(s, sub(t), p) for s, t, p in self.derivs]
        for b in self.dblocks:
            b.inputs = [sub(i) for i in b.inputs]
        self.observables = {k: sub(v) for k, v in self.observables.items()}
        for k in full:
            self.unknowns.pop(k, None)

    # ---------------------------------------------------------------- compile
    def compile(self) -> "CompiledModel":
        self.flatten()
        self.build_nets()
        self.generate()
        return Solver(self).run()


# ----------------------------------------------------------------------------
# structural analysis and symbolic solution


def _max_matching(inc: list[list[int]], n_unk: int):
    match_u = [-1] * n_unk
    match_e = [-1] * len(inc)

    def augment(e, seen):
        for u in inc[e]:
            if u in seen:
                continue
            seen.add(u)
            if match_u[u] == -1 or augment(match_u[u], seen):
                match_u[u] = e
                match_e[e] = u
                return True
        return False

    # greedy first pass
    for e, us in enumerate(inc):
        for u in us:
            if match_u[u] == -1:
                match_u[u] = e
                match_e[e] = u
                break
    for e in range(len(inc)):
        if match_e[e] == -1:
            augment(e, set())
    return match_e, match_u


def _tarjan(n, succ):
    index = [0]
    idx = [-1] * n
    low = [0] * n
    on = [False] * n
    stack = []
    out = []

    for v0 in range(n):
        if idx[v0] != -1:
            continue
        work = [(v0, 0)]
        while work:
            v, i = work.pop()
            if i == 0:
                idx[v] = low[v] = index[0]
                index[0] += 1
                stack.append(v)
                on[v] = True
            recurse = False
            nbrs = succ[v]
            while i < len(nbrs):
                w = nbrs[i]
                i += 1
                if idx[w] == -1:
                    work.append((v, i))
                    work.append((w, 0))
                    recurse = True
                    break
                if on[w]:
                    low[v] = min(low[v], idx[w])
            if recurse:
                continue
            if low[v] == idx[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on[w] = False
                    comp.append(w)
                    if w == v:
                        break
                out.append(comp)
            if work:
                u = work[-1][0]
                low[u] = min(low[u], low[v])
    return out


class Solver:
    def __init__(self, c: Compiler):
        self.c = c

    def run(self) -> "CompiledModel":
        eqs, unknowns, inc, match_e, demoted = self.structure()
        cm = self._solve(eqs, unknowns, inc, match_e, demoted)
        cm.bond_strokes = self.strokes(eqs, unknowns, match_e)
        return cm

    def strokes(self, eqs, unknowns, match_e) -> dict:
        """Causal stroke position of every bond: {(tail, head): 'head' | 'tail'}.

        The stroke sits at the end of the bond whose element receives the effort,
        i.e. opposite the element whose equation computes the bond's effort."""
        owner = {}
        for e, u in enumerate(match_e):
            if u != -1:
                owner[unknowns[u]] = eqs[e][1]
        out = {}
        for b in self.c.bonds:
            p = owner.get(b.e)
            if p == b.tail[0]:
                out[(b.tail, b.head)] = "head"
            elif p == b.head[0]:
                out[(b.tail, b.head)] = "tail"
        return out

    def structure(self):
        """Match every equation to the unknown it computes (choosing dependent storages
        where needed). Returns (eqs, unknowns, incidence, match_e, demoted)."""
        c = self.c
        states = c.states
        unknowns = list(c.unknowns.keys())
        eqs = list(c.eqs)
        # symbols that are used before being defined (e.g. a state referenced via ctx.sym) are fine
        uindex = {u: i for i, u in enumerate(unknowns)}

        def incidence(elist, uidx):
            return [[uidx[s] for s in e.free_symbols if s in uidx] for e, _p in elist]

        inc = incidence(eqs, uindex)
        match_e, _ = _max_matching(inc, len(unknowns))
        deficit = len(eqs) - sum(1 for m in match_e if m != -1)
        surplus = len(unknowns) - sum(1 for m in match_e if m != -1)
        demoted: list[State] = []
        if deficit or surplus:
            cands = [s for s in states if s.storage]
            improved = True
            while (deficit or surplus) and improved:
                improved = False
                for st in reversed(cands):
                    if st.demoted:
                        continue
                    eps = sp.Symbol(f"ddt({st.sym.name})")
                    t_eqs = eqs + [(st.der - eps, st.path)]
                    t_unk = unknowns + [st.sym]
                    t_idx = {u: i for i, u in enumerate(t_unk)}
                    t_inc = incidence(t_eqs, t_idx)
                    m_e, _ = _max_matching(t_inc, len(t_unk))
                    matched = sum(1 for m in m_e if m != -1)
                    d2, s2 = len(t_eqs) - matched, len(t_unk) - matched
                    if d2 + s2 < deficit + surplus:
                        st.demoted, st.eps = True, eps
                        demoted.append(st)
                        eqs, unknowns, uindex, inc, match_e = t_eqs, t_unk, t_idx, t_inc, m_e
                        deficit, surplus = d2, s2
                        improved = True
                        break
        if deficit or surplus:
            self._structural_error(eqs, unknowns, inc, match_e)
        if demoted:
            best = self._best_demotion(c.eqs, list(c.unknowns.keys()), states, demoted)
            if best is not None and set(id(s) for s in best) != set(id(s) for s in demoted):
                for st in demoted:
                    st.demoted, st.eps = False, None
                demoted = []
                eqs = list(c.eqs)
                unknowns = list(c.unknowns.keys())
                for st in best:
                    st.demoted, st.eps = True, sp.Symbol(f"ddt({st.sym.name})")
                    demoted.append(st)
                    eqs.append((st.der - st.eps, st.path))
                    unknowns.append(st.sym)
                uindex = {u: i for i, u in enumerate(unknowns)}
                inc = incidence(eqs, uindex)
                match_e, _ = _max_matching(inc, len(unknowns))
        return eqs, unknowns, inc, match_e, demoted

    def _solve(self, eqs, unknowns, inc, match_e, demoted) -> "CompiledModel":
        c = self.c
        # block lower triangular ordering
        n = len(eqs)
        succ = [[] for _ in range(n)]
        u_to_e = {u: e for e, u in enumerate(match_e)}
        for e in range(n):
            for u in inc[e]:
                d = u_to_e[u]
                if d != e:
                    succ[e].append(d)
        blocks = _tarjan(n, succ)
        assignments: list[tuple[sp.Symbol, sp.Expr]] = []
        for blk in blocks:
            if len(blk) == 1:
                e = blk[0]
                var = unknowns[match_e[e]]
                assignments.append((var, self._solve_one(eqs[e], var)))
            else:
                vars_ = [unknowns[match_e[e]] for e in blk]
                sol = self._solve_block([eqs[e] for e in blk], vars_)
                assignments.extend(sol)
        return CompiledModel.build(c, assignments, demoted, eqs)

    def _best_demotion(self, base_eqs, base_unk, states, demoted):
        """Among all valid sets of dependent storages choose the one whose algebraic
        system is best conditioned at the initial point (avoids e.g. dividing by
        cos(angle) when a pendulum starts near horizontal)."""
        import itertools
        c = self.c
        cands = [s for s in states if s.storage]
        k = len(demoted)
        combos = list(itertools.combinations(range(len(cands)), k))
        if len(combos) <= 1 or len(combos) > 400:
            return None
        # numeric values of everything that is known at the start
        num = {c.params.symbol(key): v for key, v in c.pvals.items()}
        num[ex.T] = float(c.settings.get("t_start", 0.0))
        for src in c.sources:
            try:
                val = float(src.expr.xreplace(num)) if src.expr is not None else float(src.fn(num[ex.T]))
            except Exception:
                val = 0.0
            num[src.sym] = val
            num[src.dsym] = 0.0
        for st in states:
            try:
                num[st.sym] = float(sp.sympify(st.init).xreplace(num))
            except Exception:
                num[st.sym] = 0.0
        for s, _t, _p in c.derivs:
            num[s] = 0.0
        for b in c.dblocks:
            for s in b.outs:
                num[s] = 0.0
        best, best_score = None, np.inf
        for combo in combos:
            dem = [cands[i] for i in combo]
            eqs = list(base_eqs) + [(st.der - sp.Symbol(f"ddt({st.sym.name})"), st.path) for st in dem]
            unk = list(base_unk) + [st.sym for st in dem]
            uidx = {u: i for i, u in enumerate(unk)}
            inc = [[uidx[s] for s in e.free_symbols if s in uidx] for e, _p in eqs]
            m_e, _ = _max_matching(inc, len(unk))
            if any(m == -1 for m in m_e) or len(eqs) != len(unk):
                continue
            vals = dict(num)
            for st in dem:
                vals.pop(st.sym, None)
                vals[sp.Symbol(f"ddt({st.sym.name})")] = 0.0
            J = np.zeros((len(eqs), len(unk)))
            try:
                for i, (e, _p) in enumerate(eqs):
                    for j in inc[i]:
                        dv = sp.diff(e, unk[j])
                        # evaluate at unknowns = 0 except where it does not matter (linear terms)
                        rest = {u: 0.0 for u in dv.free_symbols if u in uidx}
                        J[i, j] = float(dv.xreplace(vals).xreplace(rest))
                score = np.linalg.cond(J)
            except Exception:
                score = np.inf
            if not np.isfinite(score):
                score = 1e300
            if score < best_score * 0.999:
                best, best_score = dem, score
        return best

    def _solve_one(self, eqp, var):
        e, path = eqp
        a = sp.diff(e, var)
        if a != 0 and not a.has(var):
            rest = e.xreplace({var: 0})
            return -rest / a
        try:
            sols = sp.solve(e, var)
        except Exception:
            sols = []
        if not sols:
            raise CompileError(f"cannot solve {sp.sstr(e)} = 0 for {var}", path)
        # roots written with the imaginary unit (e.g. two of the three roots of a cubic)
        # are complex; the simulation code works with real numbers only
        real = [s for s in sols if not s.has(sp.I)]
        sols = real or sols
        if len(sols) > 1:
            self.c.warnings.append(f"{path}: equation for {var} has several solutions, using {sols[0]}")
        return sols[0]

    def _solve_block(self, eqps, vars_):
        exprs = [e for e, _p in eqps]
        try:
            A, b = sp.linear_eq_to_matrix(exprs, vars_)
            linear = not any(A_ij.has(*vars_) for A_ij in A)
        except Exception:
            linear = False
        if linear:
            try:
                sol = A.LUsolve(b)
            except Exception:
                hint = ("check for two sources fighting each other, or a missing resistor/damper")
                if any(str(v).startswith(("v[", "omega[")) for v in vars_):
                    hint = ("the potentials/velocities float: is a Ground (electric) or Fixed "
                            "(mechanical) reference missing?")
                raise CompileError("algebraic loop has no unique solution (" + hint + "): "
                                   + ", ".join(str(v) for v in vars_[:6]), eqps[0][1]) from None
            sol = [sp.together(s) if s.count_ops() < 200 else s for s in sol]
            return list(zip(vars_, sol))
        try:
            sols = sp.solve(exprs, vars_, dict=True)
        except Exception:
            sols = []
        if not sols:
            raise CompileError("cannot solve the nonlinear algebraic loop in "
                               + ", ".join(str(v) for v in vars_), eqps[0][1])
        real = [s for s in sols if not any(sp.sympify(x).has(sp.I) for x in s.values())]
        sols = real or sols
        return [(v, sols[0][v]) for v in vars_]

    def _structural_error(self, eqs, unknowns, inc, match_e):
        matched_u = {m for m in match_e if m != -1}
        free_u = [unknowns[i] for i in range(len(unknowns)) if i not in matched_u]
        free_e = [eqs[i] for i in range(len(eqs)) if match_e[i] == -1]
        msgs = []
        if free_u:
            names = ", ".join(str(u) for u in free_u[:6])
            hint = ""
            if any(str(u).startswith(("v[", "omega[")) for u in free_u):
                hint = " Is a Ground (electric) or Fixed (mechanical) reference missing?"
            msgs.append(f"cannot determine {names}{' …' if len(free_u) > 6 else ''}.{hint}")
        if free_e:
            where = sorted({p for _e, p in free_e if p})
            msgs.append("conflicting or redundant equations in " + ", ".join(where[:6]) +
                        " (e.g. two sources imposing the same variable, or two effort sources on a 0-junction).")
        path = None
        if free_u:
            path = self.c.unknowns.get(free_u[0])
        elif free_e:
            path = free_e[0][1]
        raise CompileError(" ".join(msgs) or "model is structurally singular", path)


# ----------------------------------------------------------------------------
# compiled model


def _is_step_derivative(a) -> bool:
    """Derivative of a piecewise-constant function (floor, ceiling): zero almost everywhere."""
    return isinstance(a, sp.Derivative) and isinstance(a.expr, (sp.floor, sp.ceiling))


def tdiff(expr, var):
    """d expr / d var for simulation code.

    Model symbols are created without assumptions, so sympy would differentiate
    e.g. ``Abs(x)`` with ``re``/``im`` parts; here every symbol is treated as real.
    Derivatives of ``floor``/``ceiling`` are zero (they are piecewise constant) and
    steps are right-continuous (``Heaviside(0) = 1``), matching the Step source.
    """
    e = sp.sympify(expr)
    rep = {s: sp.Dummy(s.name, real=True) for s in e.free_symbols | {var} if not s.is_real}
    back = {d: s for s, d in rep.items()}
    e = e.replace(sp.frac, lambda a: a - sp.floor(a))
    d = sp.diff(e.xreplace(rep), rep.get(var, var))
    d = d.replace(lambda a: isinstance(a, sp.Subs) and _is_step_derivative(a.expr), lambda a: sp.Integer(0))
    d = d.replace(_is_step_derivative, lambda a: sp.Integer(0))
    d = d.replace(lambda a: isinstance(a, sp.Heaviside), lambda a: sp.Heaviside(a.args[0], 1))
    return d.xreplace(back)


def _deps_closure(assign_syms: dict, assignments, exprs):
    """Indices of the assignments needed to evaluate exprs."""
    need = set()
    stack = []
    for e in exprs:
        stack.extend(s for s in sp.sympify(e).free_symbols if s in assign_syms)
    while stack:
        s = stack.pop()
        i = assign_syms[s]
        if i in need:
            continue
        need.add(i)
        stack.extend(x for x in assignments[i][1].free_symbols if x in assign_syms)
    return sorted(need)


class CompiledModel:
    """Everything needed to simulate, linearise and export a model."""

    @classmethod
    def build(cls, c: Compiler, assignments, demoted, all_eqs):
        self = cls()
        self.project = c.project
        self.settings = c.settings
        self.warnings = list(c.warnings)
        self.param_table = c.params
        self.param_keys = list(c.params.order)
        self.param_values_default = c.params.evaluate(c.overrides)
        self.overrides = dict(c.overrides)
        self.structural = set(c.structural)
        # snapshot to recompile from when a built-in parameter is overridden (see for_overrides)
        self._project_json = c.project.to_json() if self.structural else None
        self._variants: dict = {}
        self.states = [s for s in c.states if not s.demoted]
        self.demoted = demoted
        self.state_names = [s.sym.name for s in self.states]
        self.sources = c.sources
        self.source_names = [s.sym.name for s in c.sources]
        self.dblocks = c.dblocks
        self.equations = all_eqs
        self.assignments = assignments
        # derivative unknowns: Differentiator outputs and efforts of dependent storages
        self.dl_syms = [s for s, _t, _p in c.derivs] + [st.eps for st in demoted]
        assign_map = {s: e for s, e in assignments}
        assign_idx = {s: i for i, (s, _e) in enumerate(assignments)}
        targets = [t for _s, t, _p in c.derivs] + [st.sym for st in demoted]
        self.targets_full = []
        for tgt, (s, path) in zip(targets, [(s, p) for s, _t, p in c.derivs] + [(st.eps, st.path) for st in demoted]):
            full = cls._full_sub(tgt, assignments, assign_idx)
            if any(d in full.free_symbols for d in self.dl_syms):
                raise CompileError("derivative of a derivative is not supported (integrate the signal "
                                   "instead, or add a filter)", path)
            self.targets_full.append(full)
        self.state_ders = [s.der for s in self.states]
        self.c = c
        self.observables = c.observables
        # add every unknown and state as a plottable variable
        for s, _p in c.unknowns.items():
            self.observables.setdefault(s.name, s)
        for st in c.states:
            self.observables.setdefault(st.sym.name, st.sym)
        for s in self.dl_syms:
            self.observables.setdefault(s.name, s)
        self.obs_names = sorted(self.observables, key=_natural_key)
        self._assign_idx = assign_idx
        self._assign_map = assign_map
        self._codegen()
        return self

    @staticmethod
    def _full_sub(expr, assignments, assign_idx):
        e = sp.sympify(expr)
        for _ in range(len(assignments) + 1):
            syms = [s for s in e.free_symbols if s in assign_idx]
            if not syms:
                return e
            e = e.xreplace({s: assignments[assign_idx[s]][1] for s in syms})
        return e

    # ------------------------------------------------------------- code gen
    def _symbol_map(self):
        m = {}
        for i, st in enumerate(self.states):
            m[st.sym] = f"x[{i}]"
        for i, s in enumerate(self.dl_syms):
            m[s] = f"dl[{i}]"
        for i, src in enumerate(self.sources):
            m[src.sym] = f"u[{i}]"
            m[src.dsym] = f"du[{i}]"
        k = 0
        for b in self.dblocks:
            for s in b.outs:
                m[s] = f"d[{k}]"
                k += 1
        for i, key in enumerate(self.param_keys):
            m[self.param_table.symbol(key)] = f"p[{i}]"
        m[ex.T] = "t"
        for i, (s, _e) in enumerate(self.assignments):
            m[s] = f"a{i}"
        return m

    def _print(self, e, smap):
        e = sp.sympify(e)
        rep = {s: sp.Symbol(smap[s]) for s in e.free_symbols if s in smap}
        missing = [s for s in e.free_symbols if s not in smap]
        if missing:
            raise CompileError("internal: unresolved symbol(s) " + ", ".join(map(str, missing)))
        return _PRINTER.doprint(e.xreplace(rep))

    def _func(self, name, args, exprs, smap, ret="list"):
        need = _deps_closure(self._assign_idx, self.assignments, exprs)
        lines = [f"def {name}({args}):"]
        for i in need:
            s, e = self.assignments[i]
            lines.append(f"    a{i} = {self._print(e, smap)}")
        body = ", ".join(self._print(e, smap) for e in exprs)
        lines.append(f"    return [{body}]")
        return "\n".join(lines)

    def _codegen(self):
        smap = self._symbol_map()
        self.smap = smap
        A = "t, x, dl, u, du, d, p"
        parts = ["import math", "def _sign(v):\n    return 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)"]
        parts.append(self._func("rhs", A, self.state_ders, smap))
        obs_exprs = [self.observables[n] for n in self.obs_names]
        parts.append(self._func("obs", A, obs_exprs, smap))
        dinp = [e for b in self.dblocks for e in b.inputs]
        parts.append(self._func("dinp", A, dinp, smap))
        # delta = G xdot + c
        G_rows, c_vals = [], []
        xs = [st.sym for st in self.states]
        for T in self.targets_full:
            G_rows.append([tdiff(T, x) for x in xs])
            cv = tdiff(T, ex.T)
            for src in self.sources:
                if T.has(src.sym):
                    cv += tdiff(T, src.sym) * src.dsym
            c_vals.append(cv)
        flatG = [g for row in G_rows for g in row]
        parts.append(self._func("dmat", A, flatG + c_vals, smap))
        # sources
        src_exprs = [s.expr if s.expr is not None else sp.Integer(0) for s in self.sources]
        dsrc_exprs = [tdiff(e, ex.T) for e in src_exprs]
        parts.append(self._func("src", "t, p", src_exprs, smap))
        parts.append(self._func("dsrc", "t, p", dsrc_exprs, smap))
        # times of steps in the inputs (step/pulse sources, step() in expressions): the
        # simulator integrates up to them exactly instead of stepping over the jump
        psyms = {self.param_table.symbol(k) for k in self.param_keys} | {ex.T}
        brk = []
        for e in src_exprs + [a for _s, a in self.assignments] + self.state_ders:
            e = sp.sympify(e)
            # Heaviside(t - t0) and comparisons such as 'if time >= t0 then ... else ... end'
            args = [h.args[0] for h in e.atoms(sp.Heaviside)]
            args += [r.lhs - r.rhs for r in e.atoms(sp.core.relational.Relational)
                     if not isinstance(r, (sp.Eq, sp.Ne))]
            for arg in args:
                if arg.has(ex.T) and arg.free_symbols <= psyms:
                    a = sp.diff(arg, ex.T)
                    if a.free_symbols <= psyms - {ex.T} and a != 0:
                        brk.append(sp.simplify(ex.T - arg / a))
        self.n_breaks = len(set(brk))
        self.break_exprs = sorted(set(brk), key=sp.default_sort_key)   # also used by the C export
        parts.append(self._func("brk", "t, p", sorted(set(brk), key=sp.default_sort_key), smap))
        init_exprs = [st.init for st in self.states]
        parts.append(self._func("init", "t, p, u", init_exprs, smap))
        self.py_source = "\n\n".join(parts) + "\n"
        ns: dict = {}
        exec(compile(self.py_source, "<bondsim-model>", "exec"), ns)  # noqa: S102
        self.fn = ns
        self.n_dl = len(self.dl_syms)
        self.n_states = len(self.states)
        self._dl_linear = self._dl_linearity()

    def _dl_linearity(self):
        """Whether the state derivatives are affine in the derivative unknowns (decided
        symbolically: a numeric test at the first point can be fooled, e.g. x*sin(dl)
        looks linear while x = 0).  None = unknown, test numerically at run time."""
        if not self.dl_syms:
            return None
        try:
            for der in self.state_ders:
                full = self._full_sub(der, self.assignments, self._assign_idx)
                if any(full.has(s) for s in self.dl_syms):
                    if sp.Poly(full, *self.dl_syms).total_degree() > 1:
                        return False
            return True
        except sp.PolynomialError:
            return False
        except Exception:
            return None

    # ------------------------------------------------------------ runtime API
    def for_overrides(self, overrides: dict | None = None) -> "CompiledModel":
        """The model to use with these parameter overrides.

        Most parameters stay symbolic and are simply passed in the parameter vector,
        but some are built in numerically (discrete-block matrices and sample times,
        noise settings, data-file options, number of inputs, ...).  When an override
        changes one of those, the model is recompiled with the overrides (cached)."""
        if not overrides or not self.structural:
            return self
        ov = dict(self.overrides)
        ov.update(overrides)
        vals = self.param_table.evaluate(ov)
        changed = tuple(sorted((k, vals[k]) for k in self.structural
                               if k in vals and vals[k] != self.param_values_default.get(k)))
        if not changed:
            return self
        cm = self._variants.get(changed)
        if cm is None:
            project = mdl.Project.from_json(self._project_json, self.project.path)
            cm = Compiler(project, ov, self.settings).compile()
            if len(self._variants) >= 16:
                self._variants.pop(next(iter(self._variants)))
            self._variants[changed] = cm
        return cm

    def param_vector(self, overrides: dict | None = None) -> np.ndarray:
        ov = dict(self.overrides)
        ov.update(overrides or {})
        vals = self.param_table.evaluate(ov)
        return np.array([vals[k] for k in self.param_keys], dtype=float)

    def param_index(self, key: str) -> int:
        return self.param_keys.index(key)

    def numeric_sources(self):
        return [(i, s) for i, s in enumerate(self.sources) if s.expr is None]

    def input_values(self, t, p):
        u = self.fn["src"](t, p, )
        du = self.fn["dsrc"](t, p)
        for i, s in enumerate(self.sources):
            if s.expr is None:
                u[i] = float(s.fn(t)) if s.fn is not None else 0.0
                du[i] = float(s.dfn(t)) if s.dfn is not None else 0.0
        return u, du

    def xdot(self, t, x, u, du, d, p, return_dl=False):
        rhs = self.fn["rhs"]
        if self.n_dl == 0:
            xd = rhs(t, x, (), u, du, d, p)
            return (np.asarray(xd, dtype=float), np.zeros(0)) if return_dl else np.asarray(xd, dtype=float)
        m, n = self.n_dl, self.n_states
        zero = np.zeros(m)
        h0 = np.asarray(rhs(t, x, zero, u, du, d, p), dtype=float)
        H = np.empty((n, m))
        for k in range(m):
            ek = np.zeros(m)
            ek[k] = 1.0
            H[:, k] = np.asarray(rhs(t, x, ek, u, du, d, p), dtype=float) - h0
        gc = self.fn["dmat"](t, x, zero, u, du, d, p)
        G = np.asarray(gc[: m * n], dtype=float).reshape(m, n) if n else np.zeros((m, 0))
        cvec = np.asarray(gc[m * n:], dtype=float)
        if self._dl_linear is None:
            self._dl_linear = self._check_linear(t, x, u, du, d, p, h0, H)
        if self._dl_linear:
            M = np.eye(m) - G @ H
            dl = np.linalg.solve(M, G @ h0 + cvec)
            xd = h0 + H @ dl
        else:
            from scipy.optimize import fsolve

            def res(dlv):
                xdv = np.asarray(rhs(t, x, dlv, u, du, d, p), dtype=float)
                return dlv - (G @ xdv + cvec)
            dl = fsolve(res, np.linalg.lstsq(np.eye(m) - G @ H, G @ h0 + cvec, rcond=None)[0])
            xd = np.asarray(rhs(t, x, dl, u, du, d, p), dtype=float)
        return (xd, dl) if return_dl else xd

    def _check_linear(self, t, x, u, du, d, p, h0, H):
        m = self.n_dl
        e2 = np.full(m, 2.0)
        h2 = np.asarray(self.fn["rhs"](t, x, e2, u, du, d, p), dtype=float)
        pred = h0 + H @ e2
        return np.allclose(h2, pred, rtol=1e-7, atol=1e-9 * (1 + np.abs(h0).max(initial=0)))

    def initial_state(self, p, t0=0.0):
        u, _du = self.input_values(t0, p)
        return np.asarray(self.fn["init"](t0, p, u), dtype=float)

    def observe_all(self, t, x, dl, u, du, d, p):
        return self.fn["obs"](t, x, dl, u, du, d, p)

    # ------------------------------------------------------------- display
    def equations_text(self, max_ops=400) -> str:
        """Human readable summary of the derived equations."""
        lines = []
        xs = [st.sym for st in self.states]
        lines.append(f"States ({len(xs)}):  " + (", ".join(s.name for s in xs) or "none"))
        if self.demoted:
            lines.append("Dependent storage elements (derivative causality): " +
                         ", ".join(st.sym.name for st in self.demoted))
        if self.sources:
            lines.append("Inputs: " + ", ".join(s.sym.name for s in self.sources))
        lines.append("")
        lines.append("State equations:")
        for st in self.states:
            full = self._full_sub(st.der, self.assignments, self._assign_idx)
            if full.count_ops() < max_ops:
                try:
                    full = sp.simplify(full) if full.count_ops() < 120 else full
                except Exception:
                    pass
            lines.append(f"  d/dt {st.sym.name} = {sp.sstr(full)}")
        for s, T in zip(self.dl_syms, self.targets_full):
            lines.append(f"  {s.name} = d/dt [ {sp.sstr(T)} ]")
        if self.dblocks:
            lines.append("")
            lines.append("Discrete blocks:")
            for b in self.dblocks:
                ts = "global" if b.ts is None else f"{b.ts:g} s"
                lines.append(f"  {b.path}: {b.kind}, sample time {ts}")
        lines.append("")
        lines.append("Component equations:")
        for e, p in self.equations:
            lines.append(f"  [{p}]  0 = {sp.sstr(e)}")
        lines.append("")
        lines.append("Parameters:")
        vals = self.param_values_default
        for k in self.param_keys:
            ent = self.param_table.entries[k]
            lines.append(f"  {k} = {ent['text']}" + (f"  (= {vals[k]:g})" if ent['text'] != f"{vals[k]:g}" else "")
                         + (f" {ent['unit']}" if ent['unit'] else ""))
        return "\n".join(lines)


def _natural_key(s):
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def compile_project(project: mdl.Project, overrides: dict | None = None,
                    settings: dict | None = None) -> CompiledModel:
    return Compiler(project, overrides, settings).compile()


def causal_strokes(project: mdl.Project, diagram: mdl.Diagram, prefix: str = "") -> dict:
    """Causal stroke end of every bond in ``diagram`` (shown at path ``prefix``):
    {connection id: 'src' | 'dst'}. Bonds whose causality cannot be determined (for
    example because the model has errors) are left out."""
    try:
        strokes = Compiler(project).analyze()
    except Exception:
        return {}
    out = {}
    for cn in diagram.connections:
        try:
            a = resolve_end(diagram, prefix, cn.src)
            b = resolve_end(diagram, prefix, cn.dst)
        except Exception:
            continue
        if a is None or b is None:
            continue
        if (a, b) in strokes:
            out[cn.id] = "dst" if strokes[(a, b)] == "head" else "src"
        elif (b, a) in strokes:
            out[cn.id] = "src" if strokes[(b, a)] == "head" else "dst"
    return out
