"""Component library: port layout, parameters, icon hints and equations.

Every component type registers a generator ``gen(ctx)`` that writes its
equations through the :class:`bondsim.core.compiler.GenContext` API:

* ``ctx.P(name)``          scalar parameter symbol (value set per instance)
* ``ctx.Pval(name)``       numeric value of a parameter (for structure)
* ``ctx.Pstr(name)``       raw text of a parameter
* ``ctx.Pexpr(name)``      parameter text parsed as an expression of other parameters
* ``ctx.Pmatrix(name)``    parameter parsed as a sympy matrix (may contain parameters)
* ``ctx.inp(port)``        expression arriving at a signal input
* ``ctx.out(port, expr)``  define a signal output
* ``ctx.bond(port)``       (effort, flow) of a one-bond port, power *into* the component
* ``ctx.bonds(port)``      [(e, f, sign)] of a junction port, sign=+1 for bonds pointing in
* ``ctx.term(port)``       (across, through) of an iconic terminal, through *into* the component
* ``ctx.connected(port)``
* ``ctx.var(name)``        new algebraic unknown
* ``ctx.eq(lhs, rhs=0)``   equation lhs == rhs
* ``ctx.state(name, init, der, storage=False)``  continuous state with derivative
* ``ctx.deriv(expr)``      symbol equal to d/dt(expr)
* ``ctx.source(name, expr=None, fn=None, dfn=None)``  external input signal u(t)
* ``ctx.discrete(...)``    discrete-time block, see compiler
* ``ctx.observe(name, expr)`` variable shown in plots

Sign conventions follow the usual bond graph rules: a bond carries power in
the direction of its half arrow; ``ctx.bond`` returns the flow taken positive
into the component, so ``R: e = R*f`` holds whatever way the bond is drawn.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import sympy as sp

from . import expr as ex

# ----------------------------------------------------------------------------
# definitions


@dataclass
class PortDef:
    name: str
    kind: str                 # 'in' | 'out' | 'bond' | 'junction' | 'term'
    domain: str | None = None  # 'electric' | 'rotation' | 'translation' for terms
    side: str = "left"        # 'left' | 'right' | 'top' | 'bottom'
    optional: bool = False
    label: str = ""


@dataclass
class ParamDef:
    name: str
    default: str
    unit: str = ""
    desc: str = ""
    kind: str = "real"        # 'real' | 'text' | 'matrix' | 'choice' | 'file' | 'code'
    choices: tuple = ()


@dataclass
class CompType:
    key: str
    name: str
    category: str
    ports: list[PortDef] | Callable[[dict], list[PortDef]]
    params: list[ParamDef]
    gen: Callable | None
    icon: dict = field(default_factory=dict)
    desc: str = ""

    def port_defs(self, params: dict | None = None) -> list[PortDef]:
        if callable(self.ports):
            values = {p.name: p.default for p in self.params}
            values.update(params or {})
            try:
                return self.ports(values)
            except Exception:
                return self.ports({p.name: p.default for p in self.params})
        return list(self.ports)

    def default_params(self) -> dict[str, str]:
        return {p.name: p.default for p in self.params}


REGISTRY: dict[str, CompType] = {}


def register(key, name, category, ports, params=(), icon=None, desc=""):
    def deco(fn):
        REGISTRY[key] = CompType(key, name, category, ports,
                                 [ParamDef(*p) if isinstance(p, tuple) else p for p in params],
                                 fn, icon or {}, desc or (fn.__doc__ or "").strip())
        return fn
    return deco


def get(key: str) -> CompType:
    try:
        return REGISTRY[key]
    except KeyError:
        raise KeyError(f"unknown component type '{key}'") from None


def categories() -> dict[str, list[CompType]]:
    out: dict[str, list[CompType]] = {}
    for ct in REGISTRY.values():
        out.setdefault(ct.category, []).append(ct)
    return out


IN = lambda n="input", side="left", **kw: PortDef(n, "in", side=side, **kw)  # noqa: E731
OUT = lambda n="output", side="right", **kw: PortDef(n, "out", side=side, **kw)  # noqa: E731
BOND = lambda n="p", side="left", **kw: PortDef(n, "bond", side=side, **kw)  # noqa: E731


def TERM(n, dom, side="left", **kw):
    return PortDef(n, "term", domain=dom, side=side, **kw)


# ----------------------------------------------------------------------------
# Bond graph elements

BG = "Bond Graph"


@register("Se", "Effort source (Se)", f"{BG}/Sources", [BOND("p", "right")],
          [("effort", "1", "", "constant effort e")], {"kind": "text", "text": "Se"})
def _se(ctx):
    """Source of effort: e = effort, whatever flow is drawn."""
    e, f = ctx.bond("p")
    ctx.eq(e, ctx.source("effort", ctx.P("effort")))
    ctx.observe("e", e)
    ctx.observe("f", -f)


@register("Sf", "Flow source (Sf)", f"{BG}/Sources", [BOND("p", "right")],
          [("flow", "1", "", "constant flow f (out of the source)")], {"kind": "text", "text": "Sf"})
def _sf(ctx):
    """Source of flow: f = flow (taken positive out of the source)."""
    e, f = ctx.bond("p")
    ctx.eq(-f, ctx.source("flow", ctx.P("flow")))
    ctx.observe("e", e)
    ctx.observe("f", -f)


@register("MSe", "Modulated effort source (MSe)", f"{BG}/Sources",
          [BOND("p", "right"), IN("effort", "top")], [], {"kind": "text", "text": "MSe"})
def _mse(ctx):
    """Effort source whose value is the signal input."""
    e, f = ctx.bond("p")
    ctx.eq(e, ctx.inp("effort"))
    ctx.observe("e", e)
    ctx.observe("f", -f)


@register("MSf", "Modulated flow source (MSf)", f"{BG}/Sources",
          [BOND("p", "right"), IN("flow", "top")], [], {"kind": "text", "text": "MSf"})
def _msf(ctx):
    """Flow source whose value is the signal input."""
    e, f = ctx.bond("p")
    ctx.eq(-f, ctx.inp("flow"))
    ctx.observe("e", e)
    ctx.observe("f", -f)


@register("R", "Resistor (R)", f"{BG}/Elements", [BOND("p")],
          [("r", "1", "", "resistance: e = r * f")], {"kind": "text", "text": "R"})
def _r(ctx):
    """Linear resistor: e = r * f."""
    e, f = ctx.bond("p")
    ctx.eq(e, ctx.P("r") * f)
    ctx.observe("e", e)
    ctx.observe("f", f)


@register("C", "Capacitor (C)", f"{BG}/Elements", [BOND("p")],
          [("c", "1", "", "capacitance: e = q / c"), ("q_initial", "0", "", "initial displacement q")],
          {"kind": "text", "text": "C"})
def _c(ctx):
    """Linear capacitor: dq/dt = f, e = q / c."""
    e, f = ctx.bond("p")
    q = ctx.state("q", ctx.P("q_initial"), f, storage=True)
    ctx.eq(e, q / ctx.P("c"))
    ctx.observe("e", e)
    ctx.observe("f", f)


@register("I", "Inertia (I)", f"{BG}/Elements", [BOND("p")],
          [("i", "1", "", "inertia: f = p / i"), ("p_initial", "0", "", "initial momentum p")],
          {"kind": "text", "text": "I"})
def _i(ctx):
    """Linear inertia: dp/dt = e, f = p / i."""
    e, f = ctx.bond("p")
    p = ctx.state("p", ctx.P("p_initial"), e, storage=True)
    ctx.eq(f, p / ctx.P("i"))
    ctx.observe("e", e)
    ctx.observe("f", f)


@register("TF", "Transformer (TF)", f"{BG}/Elements", [BOND("p1"), BOND("p2", "right")],
          [("r", "1", "", "ratio: e1 = r*e2, f2 = r*f1")], {"kind": "text", "text": "TF"})
def _tf(ctx):
    """Transformer: p1.e = r * p2.e and p2.f = r * p1.f (power in at p1, out at p2)."""
    e1, f1 = ctx.bond("p1")
    e2, f2 = ctx.bond("p2")
    r = ctx.P("r")
    ctx.eq(e1, r * e2)
    ctx.eq(-f2, r * f1)
    for n, v in (("p1.e", e1), ("p1.f", f1), ("p2.e", e2), ("p2.f", -f2)):
        ctx.observe(n, v)


@register("GY", "Gyrator (GY)", f"{BG}/Elements", [BOND("p1"), BOND("p2", "right")],
          [("r", "1", "", "ratio: e1 = r*f2, e2 = r*f1")], {"kind": "text", "text": "GY"})
def _gy(ctx):
    """Gyrator: p1.e = r * p2.f and p2.e = r * p1.f (power in at p1, out at p2)."""
    e1, f1 = ctx.bond("p1")
    e2, f2 = ctx.bond("p2")
    r = ctx.P("r")
    ctx.eq(e1, r * (-f2))
    ctx.eq(e2, r * f1)
    for n, v in (("p1.e", e1), ("p1.f", f1), ("p2.e", e2), ("p2.f", -f2)):
        ctx.observe(n, v)


@register("MTF", "Modulated transformer (MTF)", f"{BG}/Elements",
          [BOND("p1"), BOND("p2", "right"), IN("r", "top")], [], {"kind": "text", "text": "MTF"})
def _mtf(ctx):
    """Transformer with ratio from the signal input r."""
    e1, f1 = ctx.bond("p1")
    e2, f2 = ctx.bond("p2")
    r = ctx.inp("r")
    ctx.eq(e1, r * e2)
    ctx.eq(-f2, r * f1)
    for n, v in (("p1.e", e1), ("p1.f", f1), ("p2.e", e2), ("p2.f", -f2)):
        ctx.observe(n, v)


@register("MGY", "Modulated gyrator (MGY)", f"{BG}/Elements",
          [BOND("p1"), BOND("p2", "right"), IN("r", "top")], [], {"kind": "text", "text": "MGY"})
def _mgy(ctx):
    """Gyrator with ratio from the signal input r."""
    e1, f1 = ctx.bond("p1")
    e2, f2 = ctx.bond("p2")
    r = ctx.inp("r")
    ctx.eq(e1, r * (-f2))
    ctx.eq(e2, r * f1)
    for n, v in (("p1.e", e1), ("p1.f", f1), ("p2.e", e2), ("p2.f", -f2)):
        ctx.observe(n, v)


@register("Zero", "0-junction", f"{BG}/Junctions",
          [PortDef("p", "junction"), OUT("effort", "top", optional=True)], [],
          {"kind": "text", "text": "0", "round": True})
def _zero(ctx):
    """0-junction: equal efforts, flows sum to zero. Optional output: the common effort."""
    bonds = ctx.bonds("p")
    if len(bonds) < 1:
        return
    e0 = bonds[0][0]
    for e, _f, _s in bonds[1:]:
        ctx.eq(e, e0)
    ctx.eq(sum(s * f for _e, f, s in bonds), 0)
    ctx.observe("e", e0)
    ctx.out("effort", e0)


@register("One", "1-junction", f"{BG}/Junctions",
          [PortDef("p", "junction"), OUT("flow", "top", optional=True)], [],
          {"kind": "text", "text": "1", "round": True})
def _one(ctx):
    """1-junction: equal flows, efforts sum to zero. Optional output: the common flow
    (direction of the first bond)."""
    bonds = ctx.bonds("p")
    if len(bonds) < 1:
        return
    f0 = bonds[0][1]
    for _e, f, _s in bonds[1:]:
        ctx.eq(f, f0)
    ctx.eq(sum(s * e for e, _f, s in bonds), 0)
    ctx.observe("f", f0)
    ctx.out("flow", f0)


@register("De", "Effort sensor (De)", f"{BG}/Sensors", [BOND("p"), OUT("effort", "right")], [],
          {"kind": "text", "text": "De"})
def _de(ctx):
    """Effort sensor: draws no flow, outputs the effort."""
    e, f = ctx.bond("p")
    ctx.eq(f, 0)
    ctx.out("effort", e)


@register("Df", "Flow sensor (Df)", f"{BG}/Sensors", [BOND("p"), OUT("flow", "right")], [],
          {"kind": "text", "text": "Df"})
def _df(ctx):
    """Flow sensor: zero effort, outputs the flow (positive along the bond)."""
    e, f = ctx.bond("p")
    ctx.eq(e, 0)
    ctx.out("flow", f)


@register("Dq", "Displacement sensor (∫f)", f"{BG}/Sensors", [BOND("p"), OUT("q", "right")],
          [("q_initial", "0", "", "initial displacement")], {"kind": "text", "text": "Dq"})
def _dq(ctx):
    """Zero-effort sensor that outputs the integrated flow (position / angle)."""
    e, f = ctx.bond("p")
    ctx.eq(e, 0)
    q = ctx.state("q", ctx.P("q_initial"), f)
    ctx.out("q", q)


# ----------------------------------------------------------------------------
# Iconic diagrams (ideal physical models)

ID = "Iconic Diagrams"


def _twoterm(ctx, a="p", b="n", optional_b=False):
    """Across difference and through variable of a two-terminal element."""
    va, ia = ctx.term(a)
    if optional_b and not ctx.connected(b):
        vb, ib = 0, None
    else:
        vb, ib = ctx.term(b)
    if ib is not None:
        ctx.eq(ia + ib, 0)
    return va - vb, ia


@register("VoltageSource", "Voltage source", f"{ID}/Electric",
          [TERM("p", "electric", "top"), TERM("n", "electric", "bottom"),
           IN("V", "left", optional=True)],
          [("V", "24", "V", "voltage when the input is not connected")],
          {"kind": "symbol", "name": "vsource"})
def _vsrc(ctx):
    """Ideal voltage source u = V (or the signal input when connected)."""
    u, i = _twoterm(ctx)
    val = ctx.inp("V") if ctx.connected("V") else ctx.source("V", ctx.P("V"))
    ctx.eq(u, val)
    ctx.observe("u", u)
    ctx.observe("i", -i)


@register("CurrentSource", "Current source", f"{ID}/Electric",
          [TERM("p", "electric", "top"), TERM("n", "electric", "bottom"),
           IN("I", "left", optional=True)],
          [("I", "1", "A", "current when the input is not connected")],
          {"kind": "symbol", "name": "isource"})
def _isrc(ctx):
    """Ideal current source pushing I out of the + terminal."""
    u, i = _twoterm(ctx)
    val = ctx.inp("I") if ctx.connected("I") else ctx.source("I", ctx.P("I"))
    ctx.eq(-i, val)
    ctx.observe("u", u)
    ctx.observe("i", -i)


@register("Resistor", "Resistor", f"{ID}/Electric",
          [TERM("p", "electric", "left"), TERM("n", "electric", "right")],
          [("R", "1", "ohm", "resistance")], {"kind": "symbol", "name": "resistor"})
def _res(ctx):
    """u = R * i."""
    u, i = _twoterm(ctx)
    ctx.eq(u, ctx.P("R") * i)
    ctx.observe("u", u)
    ctx.observe("i", i)


@register("Inductor", "Inductor", f"{ID}/Electric",
          [TERM("p", "electric", "left"), TERM("n", "electric", "right")],
          [("L", "1e-3", "H", "inductance"), ("i_initial", "0", "A", "initial current")],
          {"kind": "symbol", "name": "inductor"})
def _ind(ctx):
    """L di/dt = u (state: flux linkage)."""
    u, i = _twoterm(ctx)
    lam = ctx.state("flux", ctx.P("L") * ctx.P("i_initial"), u, storage=True)
    ctx.eq(i, lam / ctx.P("L"))
    ctx.observe("u", u)
    ctx.observe("i", i)


@register("Capacitor", "Capacitor", f"{ID}/Electric",
          [TERM("p", "electric", "left"), TERM("n", "electric", "right")],
          [("C", "1e-3", "F", "capacitance"), ("u_initial", "0", "V", "initial voltage")],
          {"kind": "symbol", "name": "capacitor"})
def _cap(ctx):
    """C du/dt = i (state: charge)."""
    u, i = _twoterm(ctx)
    q = ctx.state("q", ctx.P("C") * ctx.P("u_initial"), i, storage=True)
    ctx.eq(u, q / ctx.P("C"))
    ctx.observe("u", u)
    ctx.observe("i", i)


@register("Ground", "Ground", f"{ID}/Electric", [TERM("p", "electric", "top")], [],
          {"kind": "symbol", "name": "ground"})
def _gnd(ctx):
    """Electrical reference: potential 0."""
    v, _i = ctx.term("p")
    ctx.eq(v, 0)


@register("VoltageSensor", "Voltage sensor", f"{ID}/Electric",
          [TERM("p", "electric", "top"), TERM("n", "electric", "bottom"), OUT("u", "right")], [],
          {"kind": "symbol", "name": "vsensor"})
def _vsens(ctx):
    """Measures the voltage between + and -, draws no current."""
    u, i = _twoterm(ctx)
    ctx.eq(i, 0)
    ctx.out("u", u)


@register("CurrentSensor", "Current sensor", f"{ID}/Electric",
          [TERM("p", "electric", "left"), TERM("n", "electric", "right"), OUT("i", "top")], [],
          {"kind": "symbol", "name": "isensor"})
def _isens(ctx):
    """Measures the current from + to -, zero voltage drop."""
    u, i = _twoterm(ctx)
    ctx.eq(u, 0)
    ctx.out("i", i)


@register("DCMotor", "DC motor (ideal)", f"{ID}/Electric",
          [TERM("p", "electric", "top"), TERM("n", "electric", "bottom"),
           TERM("shaft", "rotation", "right"), TERM("housing", "rotation", "left", optional=True)],
          [("k", "0.6", "N.m/A", "motor constant: T = k*i, u = k*omega")],
          {"kind": "symbol", "name": "motor"})
def _motor(ctx):
    """Ideal DC motor (gyrator). The housing is fixed when it is not connected."""
    u, i = _twoterm(ctx)
    ws, ts = ctx.term("shaft")
    if ctx.connected("housing"):
        wh, th = ctx.term("housing")
        ctx.eq(th, ctx.P("k") * i)
    else:
        wh = 0
    k = ctx.P("k")
    ctx.eq(u, k * (ws - wh))
    ctx.eq(ts, -k * i)
    ctx.observe("u", u)
    ctx.observe("i", i)
    ctx.observe("omega", ws - wh)
    ctx.observe("T", k * i)


# --- mechanics -------------------------------------------------------------

def _mech(dom):
    return {"rotation": ("omega", "T", "rad/s", "N.m"),
            "translation": ("v", "F", "m/s", "N")}[dom]


def _mass_like(dom, key, title, pname, unit, icon):
    w, tq, _wu, _tu = _mech(dom)

    @register(key, title, f"{ID}/{dom.capitalize()}",
              [TERM("a", dom, "left"), TERM("b", dom, "right", optional=True)],
              [(pname, "1", unit, title.lower()), (f"{w}_initial", "0", "", f"initial {w}")],
              {"kind": "symbol", "name": icon})
    def _g(ctx):
        va, ta = ctx.term("a")
        tot = ta
        if ctx.connected("b"):
            vb, tb = ctx.term("b")
            ctx.eq(vb, va)
            tot = ta + tb
        m = ctx.P(pname)
        p = ctx.state("p", m * ctx.P(f"{w}_initial"), tot, storage=True)
        ctx.eq(va, p / m)
        ctx.observe(w, va)
        ctx.observe(tq, tot)
    _g.__doc__ = f"{title}: d(p)/dt = net {tq}, {w} = p/{pname}. Both flanges move together."
    return _g


_mass_like("rotation", "Inertia", "Inertia", "J", "kg.m2", "inertia")
_mass_like("translation", "Mass", "Mass", "m", "kg", "mass")


def _damper(dom, key, title, icon):
    w, tq, _wu, tu = _mech(dom)

    @register(key, title, f"{ID}/{dom.capitalize()}",
              [TERM("a", dom, "left"), TERM("b", dom, "right", optional=True)],
              [("d", "0.1", f"{tu}.s/{'rad' if dom == 'rotation' else 'm'}", "damping coefficient")],
              {"kind": "symbol", "name": icon})
    def _g(ctx):
        dv, t = _twoterm(ctx, "a", "b", optional_b=True)
        ctx.eq(t, ctx.P("d") * dv)
        ctx.observe(w, dv)
        ctx.observe(tq, t)
    _g.__doc__ = f"{title}: {tq} = d * relative {w}. An unconnected flange b is fixed to the world."
    return _g


_damper("rotation", "RotationalDamper", "Rotational damper / friction", "damper")
_damper("translation", "Damper", "Damper / friction", "damper")


def _spring(dom, key, title):
    w, tq, _wu, tu = _mech(dom)

    @register(key, title, f"{ID}/{dom.capitalize()}",
              [TERM("a", dom, "left"), TERM("b", dom, "right", optional=True)],
              [("k", "1", f"{tu}/{'rad' if dom == 'rotation' else 'm'}", "stiffness"),
               ("x_initial", "0", "", "initial deflection")],
              {"kind": "symbol", "name": "spring"})
    def _g(ctx):
        dv, t = _twoterm(ctx, "a", "b", optional_b=True)
        x = ctx.state("x", ctx.P("x_initial"), dv, storage=True)
        ctx.eq(t, ctx.P("k") * x)
        ctx.observe(w, dv)
        ctx.observe(tq, t)
    _g.__doc__ = f"{title}: {tq} = k * deflection. An unconnected flange b is fixed."
    return _g


_spring("rotation", "RotationalSpring", "Rotational spring")
_spring("translation", "Spring", "Spring")


def _effort_source(dom, key, title):
    w, tq, _wu, tu = _mech(dom)

    @register(key, title, f"{ID}/{dom.capitalize()}",
              [TERM("a", dom, "right"), TERM("ref", dom, "left", optional=True),
               IN(tq, "top", optional=True)],
              [(tq, "1", tu, f"{tq} when the input is not connected")],
              {"kind": "symbol", "name": "tsource"})
    def _g(ctx):
        dv, t = _twoterm(ctx, "a", "ref", optional_b=True)
        val = ctx.inp(tq) if ctx.connected(tq) else ctx.source(tq, ctx.P(tq))
        ctx.eq(-t, val)
        ctx.observe(w, dv)
        ctx.observe(tq, -t)
    _g.__doc__ = f"{title}: applies {tq} on flange a (reaction on ref, fixed if unconnected)."
    return _g


_effort_source("rotation", "TorqueSource", "Torque source")
_effort_source("translation", "ForceSource", "Force source")


def _flow_source(dom, key, title):
    w, tq, wu, _tu = _mech(dom)

    @register(key, title, f"{ID}/{dom.capitalize()}",
              [TERM("a", dom, "right"), TERM("ref", dom, "left", optional=True),
               IN(w, "top", optional=True)],
              [(w, "1", wu, f"{w} when the input is not connected")],
              {"kind": "symbol", "name": "vsource"})
    def _g(ctx):
        dv, t = _twoterm(ctx, "a", "ref", optional_b=True)
        val = ctx.inp(w) if ctx.connected(w) else ctx.source(w, ctx.P(w))
        ctx.eq(dv, val)
        ctx.observe(w, dv)
        ctx.observe(tq, -t)
    _g.__doc__ = f"{title}: imposes {w} on flange a."
    return _g


_flow_source("rotation", "AngularVelocitySource", "Angular velocity source")
_flow_source("translation", "VelocitySource", "Velocity source")


def _fixed(dom, key, title):
    @register(key, title, f"{ID}/{dom.capitalize()}", [TERM("a", dom, "top")], [],
              {"kind": "symbol", "name": "fixed"})
    def _g(ctx):
        v, _t = ctx.term("a")
        ctx.eq(v, 0)
    _g.__doc__ = f"{title}: the world, velocity 0."
    return _g


_fixed("rotation", "FixedRotation", "Fixed (rotation)")
_fixed("translation", "Fixed", "Fixed (translation)")


def _sensors(dom):
    w, tq, _wu, _tu = _mech(dom)
    pos = "phi" if dom == "rotation" else "x"
    D = dom.capitalize()
    title_pos = "Angle sensor" if dom == "rotation" else "Position sensor"
    title_vel = "Angular velocity sensor" if dom == "rotation" else "Velocity sensor"
    title_eff = "Torque sensor" if dom == "rotation" else "Force sensor"
    pre = "Rot" if dom == "rotation" else ""

    @register(f"{pre}PositionSensor" if pre else "PositionSensor", title_pos, f"{ID}/{D}",
              [TERM("a", dom, "left"), OUT(pos, "right")],
              [(f"{pos}_initial", "0", "", "initial value")], {"kind": "symbol", "name": "sensor"})
    def _pos(ctx):
        v, t = ctx.term("a")
        ctx.eq(t, 0)
        q = ctx.state(pos, ctx.P(f"{pos}_initial"), v)
        ctx.out(pos, q)
    _pos.__doc__ = f"{title_pos}: integrates the {w} of the flange (absolute)."

    @register(f"{pre}VelocitySensor", title_vel, f"{ID}/{D}",
              [TERM("a", dom, "left"), OUT(w, "right")], [], {"kind": "symbol", "name": "sensor"})
    def _vel(ctx):
        v, t = ctx.term("a")
        ctx.eq(t, 0)
        ctx.out(w, v)
    _vel.__doc__ = f"{title_vel}: outputs the absolute {w} of the flange."

    @register(f"{pre}EffortSensor" if pre else "ForceSensor", title_eff, f"{ID}/{D}",
              [TERM("a", dom, "left"), TERM("b", dom, "right"), OUT(tq, "top")], [],
              {"kind": "symbol", "name": "sensor"})
    def _eff(ctx):
        dv, t = _twoterm(ctx, "a", "b")
        ctx.eq(dv, 0)
        ctx.out(tq, t)
    _eff.__doc__ = f"{title_eff}: rigid in-line sensor, outputs the transmitted {tq}."


_sensors("rotation")
_sensors("translation")


@register("Gearbox", "Gearbox", f"{ID}/Rotation",
          [TERM("a", "rotation", "left"), TERM("b", "rotation", "right")],
          [("n", "5625/361", "", "reduction ratio: omega_a = n * omega_b")],
          {"kind": "symbol", "name": "gear"})
def _gear(ctx):
    """Ideal gearbox: omega_a = n*omega_b, T_b = n*T_a."""
    wa, ta = ctx.term("a")
    wb, tb = ctx.term("b")
    n = ctx.P("n")
    ctx.eq(wa, n * wb)
    ctx.eq(tb, -n * ta)
    ctx.observe("omega_in", wa)
    ctx.observe("omega_out", wb)
    ctx.observe("T_in", ta)
    ctx.observe("T_out", -tb)


@register("Wheel", "Wheel (rotation → translation)", f"{ID}/Translation",
          [TERM("a", "rotation", "left"), TERM("b", "translation", "right")],
          [("r", "0.0505", "m", "wheel radius: v = r*omega")],
          {"kind": "symbol", "name": "wheel"})
def _wheel(ctx):
    """Rolling wheel without slip: v = r * omega, F = T / r."""
    wa, ta = ctx.term("a")
    vb, fb = ctx.term("b")
    r = ctx.P("r")
    ctx.eq(vb, r * wa)
    ctx.eq(ta, -r * fb)
    ctx.observe("omega", wa)
    ctx.observe("v", vb)
    ctx.observe("F", -fb)


# ----------------------------------------------------------------------------
# Signal blocks

SG = "Signal"


def _signed_inputs(params):
    signs = re.sub(r"[^+-]", "", str(params.get("signs", "+-"))) or "+"
    return [IN(f"input{i + 1}", "left", label=s) for i, s in enumerate(signs)] + [OUT()]


MAX_INPUTS = 64     # a typo such as 1e9 inputs must not build a billion ports


def _n_inputs(params, key="inputs"):
    try:
        n = min(MAX_INPUTS, max(1, int(float(params.get(key, "2")))))
    except (ValueError, OverflowError):
        n = 2
    return [IN(f"input{i + 1}") for i in range(n)] + [OUT()]


def _source(key, title, params, icon_text, desc, make):
    @register(key, title, f"{SG}/Sources", [OUT()], params, {"kind": "block", "text": icon_text})
    def _g(ctx):
        expr, fn, dfn = make(ctx)
        ctx.out("output", ctx.source("output", expr, fn, dfn))
    _g.__doc__ = desc
    return _g


_source("Constant", "Constant", [("value", "1", "", "")], "C", "Constant value.",
        lambda c: (c.P("value"), None, None))
_source("Step", "Step", [("amplitude", "1", "", ""), ("start_time", "0", "s", ""),
                         ("initial", "0", "", "value before the step")], "⎍",
        "Step from 'initial' to 'initial+amplitude' at start_time.",
        lambda c: (c.P("initial") + c.P("amplitude") * sp.Heaviside(ex.T - c.P("start_time"), 1), None, None))
_source("Ramp", "Ramp", [("slope", "1", "", "per second"), ("start_time", "0", "s", ""),
                         ("initial", "0", "", "")], "⟋",
        "Ramp with the given slope starting at start_time.",
        lambda c: (c.P("initial") + c.P("slope") * sp.Max(ex.T - c.P("start_time"), 0), None, None))
_source("Sine", "Sine wave", [("amplitude", "1", "", ""), ("frequency", "1", "Hz", ""),
                              ("phase", "0", "rad", ""), ("offset", "0", "", ""),
                              ("start_time", "0", "s", "output is 'offset' before this")], "∿",
        "amplitude*sin(2*pi*frequency*(t-start_time) + phase) + offset.",
        lambda c: (c.P("offset") + c.P("amplitude") * sp.Heaviside(ex.T - c.P("start_time"), 1)
                   * sp.sin(2 * sp.pi * c.P("frequency") * (ex.T - c.P("start_time")) + c.P("phase")),
                   None, None))
_source("Pulse", "Pulse", [("amplitude", "1", "", ""), ("start_time", "1", "s", ""),
                           ("stop_time", "2", "s", "")], "⊓",
        "amplitude between start_time and stop_time, 0 otherwise.",
        lambda c: (c.P("amplitude") * (sp.Heaviside(ex.T - c.P("start_time"), 1)
                                       - sp.Heaviside(ex.T - c.P("stop_time"), 1)), None, None))


@register("WaveGenerator", "Wave generator", f"{SG}/Sources", [OUT()],
          [ParamDef("shape", "square", "", "", "choice", ("square", "triangle", "sawtooth", "sine")),
           ("amplitude", "1", "", ""), ("frequency", "1", "Hz", ""), ("offset", "0", "", "")],
          {"kind": "block", "text": "⊓⊔"})
def _wave(ctx):
    """Periodic square / triangle / sawtooth / sine wave."""
    shape = ctx.Pstr("shape").strip().lower()
    A, f, off = ctx.P("amplitude"), ctx.P("frequency"), ctx.P("offset")
    ph = ex.T * f - sp.floor(ex.T * f)  # 0..1
    if shape == "sine":
        e = sp.sin(2 * sp.pi * f * ex.T)
    elif shape == "triangle":
        e = 1 - 4 * sp.Abs(ph - sp.Rational(1, 2))
    elif shape == "sawtooth":
        e = 2 * ph - 1
    else:
        e = sp.Piecewise((1, ph < sp.Rational(1, 2)), (-1, True))
    ctx.out("output", ctx.source("output", off + A * e))


@register("Noise", "Gaussian noise", f"{SG}/Sources", [OUT()],
          [("std", "0.01", "", "standard deviation"), ("mean", "0", "", ""),
           ("sample_time", "0.001", "s", "a new random value every sample_time"),
           ("seed", "1", "", "random seed (same seed gives the same noise)")],
          {"kind": "block", "text": "≈"})
def _noise(ctx):
    """Band-limited white noise: a new Gaussian sample every sample_time."""
    std, mean = ctx.Pval("std"), ctx.Pval("mean")
    ts = max(ctx.Pval("sample_time"), 1e-9)
    seed = int(ctx.Pval("seed"))
    cache: dict = {}

    def fn(t, _std=std, _mean=mean, _ts=ts, _seed=seed):
        k = int(np.floor(t / _ts + 1e-9))
        blk = k // 4096
        if blk not in cache:
            cache[blk] = np.random.default_rng(_seed * 1_000_003 + blk).standard_normal(4096)
        return _mean + _std * cache[blk][k % 4096]

    ctx.out("output", ctx.source("output", None, fn, lambda t: 0.0))


@register("DataFromFile", "Data from file", f"{SG}/Sources", [OUT()],
          [ParamDef("file", "", "", "CSV/TXT file with a time column", "file"),
           ("column", "2", "", "column number of the signal (1 = first)"),
           ("time_column", "1", "", "column number of time"),
           ParamDef("interpolation", "linear", "", "", "choice", ("linear", "hold")),
           ("time_offset", "0", "s", "shift the data in time"),
           ("scale", "1", "", "multiply the data by this")],
          {"kind": "block", "text": "📄"})
def _dff(ctx):
    """Reads a measured signal from a text/CSV file and plays it back."""
    from .datafile import load_columns
    path = ctx.Pstr("file").strip()
    if not path:
        ctx.error("no file selected")
    data = load_columns(ctx.resolve_path(path))
    tc, vc = int(ctx.Pval("time_column")) - 1, int(ctx.Pval("column")) - 1
    if max(tc, vc) >= data.shape[1]:
        ctx.error(f"file has only {data.shape[1]} columns")
    if min(tc, vc) < 0:
        ctx.error("column numbers start at 1")
    tt = data[:, tc] + ctx.Pval("time_offset")
    yy = data[:, vc] * ctx.Pval("scale")
    order = np.argsort(tt, kind="stable")    # keep the order of points with equal times (jumps)
    tt, yy = tt[order], yy[order]
    if ctx.Pstr("interpolation").strip().lower().startswith("h"):
        def fn(t):
            i = np.searchsorted(tt, t, side="right") - 1
            return float(yy[min(max(i, 0), len(yy) - 1)])
        dfn = lambda t: 0.0  # noqa: E731
    else:
        fn = lambda t: float(np.interp(t, tt, yy))  # noqa: E731
        # exact derivative of the interpolated signal: slope of the segment containing t
        # (right-sided at the data points, 0 where the data is held outside its range)
        dt = np.diff(tt)
        slope = np.divide(np.diff(yy), dt, out=np.zeros_like(dt), where=dt > 0)

        def dfn(t):
            i = np.searchsorted(tt, t, side="right") - 1
            return float(slope[i]) if 0 <= i < len(slope) else 0.0
    ctx.out("output", ctx.source("output", None, fn, dfn))


# --- math --------------------------------------------------------------------

@register("Gain", "Gain", f"{SG}/Math", [IN(), OUT()], [("K", "1", "", "")],
          {"kind": "triangle", "text": "K"})
def _gain(ctx):
    """output = K * input."""
    ctx.out("output", ctx.P("K") * ctx.inp("input"))


@register("Sum", "Sum / difference", f"{SG}/Math", _signed_inputs,
          [ParamDef("signs", "+-", "", "one + or - per input", "text")],
          {"kind": "round", "text": "Σ"})
def _sum(ctx):
    """output = ±input1 ± input2 ... (signs parameter)."""
    signs = re.sub(r"[^+-]", "", ctx.Pstr("signs")) or "+"
    tot = 0
    for i, s in enumerate(signs):
        v = ctx.inp(f"input{i + 1}")
        tot += v if s == "+" else -v
    ctx.out("output", tot)


@register("Product", "Product", f"{SG}/Math", lambda p: _n_inputs(p),
          [("inputs", "2", "", "number of inputs")], {"kind": "round", "text": "×"})
def _prod(ctx):
    """output = input1 * input2 * ..."""
    n = int(ctx.Pval("inputs"))
    out = 1
    for i in range(n):
        out *= ctx.inp(f"input{i + 1}")
    ctx.out("output", out)


@register("Divide", "Divide", f"{SG}/Math", [IN("numerator"), IN("denominator"), OUT()], [],
          {"kind": "block", "text": "÷"})
def _div(ctx):
    """output = numerator / denominator."""
    ctx.out("output", ctx.inp("numerator") / ctx.inp("denominator"))


@register("Expression", "Expression / function", f"{SG}/Math", lambda p: _n_inputs(p),
          [("inputs", "1", "", "number of inputs"),
           ParamDef("expression", "sin(input1)", "", "use input1, input2, ... and t", "text")],
          {"kind": "block", "text": "f(u)"})
def _expr(ctx):
    """output = any expression of input1..inputN, t and the usual functions."""
    n = int(ctx.Pval("inputs"))
    scope = {f"input{i + 1}": ctx.inp(f"input{i + 1}") for i in range(n)}
    if n == 1:
        scope["u"] = scope["input1"]
        scope["input"] = scope["input1"]
    ctx.out("output", ctx.parse(ctx.Pstr("expression"), scope))


@register("Limiter", "Limiter / saturation", f"{SG}/Nonlinear", [IN(), OUT()],
          [("minimum", "-12", "", ""), ("maximum", "12", "", "")], {"kind": "block", "text": "⟋̲̅"})
def _lim(ctx):
    """output = input clipped to [minimum, maximum]."""
    ctx.out("output", sp.Min(sp.Max(ctx.inp("input"), ctx.P("minimum")), ctx.P("maximum")))


@register("DeadZone", "Dead zone", f"{SG}/Nonlinear", [IN(), OUT()],
          [("width", "0.1", "", "half width of the dead zone")], {"kind": "block", "text": "–⟋"})
def _dz(ctx):
    """Zero inside ±width, input ∓ width outside."""
    u, w = ctx.inp("input"), ctx.P("width")
    ctx.out("output", sp.Piecewise((u - w, u > w), (u + w, u < -w), (0, True)))


@register("Abs", "Absolute value", f"{SG}/Nonlinear", [IN(), OUT()], [], {"kind": "block", "text": "|u|"})
def _abs(ctx):
    """output = |input|."""
    ctx.out("output", sp.Abs(ctx.inp("input")))


@register("Switch", "Switch", f"{SG}/Nonlinear",
          [IN("input1"), IN("control"), IN("input2"), OUT()],
          [("threshold", "0", "", "control > threshold selects input1")],
          {"kind": "block", "text": "⇄"})
def _switch(ctx):
    """output = input1 if control > threshold else input2 (useful as a safety cut-off)."""
    ctx.out("output", sp.Piecewise((ctx.inp("input1"), ctx.inp("control") > ctx.P("threshold")),
                                   (ctx.inp("input2"), True)))


# --- dynamics ----------------------------------------------------------------

@register("Integrator", "Integrator", f"{SG}/Dynamic", [IN(), OUT()],
          [("initial", "0", "", "initial output")], {"kind": "block", "text": "∫"})
def _int(ctx):
    """output = initial + ∫ input dt."""
    x = ctx.state("state", ctx.P("initial"), ctx.inp("input"))
    ctx.out("output", x)


@register("Differentiator", "Differentiator", f"{SG}/Dynamic", [IN(), OUT()], [],
          {"kind": "block", "text": "d/dt"})
def _diff(ctx):
    """Exact time derivative of the input (the input must be smooth)."""
    ctx.out("output", ctx.deriv(ctx.inp("input")))


@register("FirstOrderLowPass", "Low-pass filter (1st order)", f"{SG}/Dynamic", [IN(), OUT()],
          [("tau", "0.01", "s", "time constant: tau*dy/dt + y = u"), ("initial", "0", "", "")],
          {"kind": "block", "text": "LPF"})
def _lpf(ctx):
    """tau * dy/dt + y = input."""
    y = ctx.state("state", ctx.P("initial"), (ctx.inp("input") - ctx.sym("state")) / ctx.P("tau"))
    ctx.out("output", y)


def tf_to_ss(num, den):
    """Controllable canonical realisation of num/den (lists, highest power first)."""
    num = list(num) or [0]
    den = list(den)
    if not den:
        raise ValueError("the denominator is empty")
    while len(den) > 1 and den[0] == 0:
        den.pop(0)
    while len(num) > 1 and num[0] == 0:
        num.pop(0)
    if den[0] == 0:
        raise ValueError("denominator is zero")
    n = len(den) - 1
    if len(num) > n + 1:
        raise ValueError("transfer function has more zeros than poles (not causal); "
                         "use a Differentiator or add poles")
    a0 = den[0]
    den = [d / a0 for d in den]
    num = [0] * (n + 1 - len(num)) + [c / a0 for c in num]
    b0 = num[0]
    A = sp.zeros(n, n)
    for i in range(n - 1):
        A[i, i + 1] = 1
    for j in range(n):
        A[n - 1, j] = -den[n - j] if n else 0
    B = sp.zeros(n, 1)
    if n:
        B[n - 1, 0] = 1
    C = sp.zeros(1, n)
    for j in range(n):
        C[0, j] = num[n - j] - den[n - j] * b0
    D = sp.Matrix([[b0]])
    return A, B, C, D


def _ss_equations(ctx, A, B, C, D, inputs, out_ports, x0=None):
    n = A.shape[0]
    xs = [ctx.sym(f"x{i + 1}") for i in range(n)]
    u = sp.Matrix(inputs)
    xv = sp.Matrix(xs) if n else sp.zeros(0, 1)
    dx = A * xv + B * u if n else sp.zeros(0, 1)
    for i in range(n):
        ctx.state(f"x{i + 1}", x0[i] if x0 is not None else 0, dx[i])
    y = (C * xv if n else sp.zeros(C.shape[0], 1)) + D * u
    for k, name in enumerate(out_ports):
        ctx.out(name, y[k])


@register("TransferFunction", "Transfer function (s)", f"{SG}/Dynamic", [IN(), OUT()],
          [ParamDef("numerator", "[1]", "", "coefficients, highest power of s first", "matrix"),
           ParamDef("denominator", "[1 1]", "", "coefficients, highest power of s first", "matrix")],
          {"kind": "block", "text": "N(s)/D(s)"})
def _tfblk(ctx):
    """Continuous linear transfer function num(s)/den(s)."""
    num = ctx.Pvector("numerator")
    den = ctx.Pvector("denominator")
    try:
        A, B, C, D = tf_to_ss(num, den)
    except ValueError as err:
        ctx.error(str(err))
    _ss_equations(ctx, A, B, C, D, [ctx.inp("input")], ["output"])


def _ss_ports(p, prefix_in="input", prefix_out="output"):
    nb = ex.matrix_shape(p.get("B", "[1]"))
    nc = ex.matrix_shape(p.get("C", "[1]"))
    m = max(1, nb[1])
    q = max(1, nc[0])
    ins = [IN(f"{prefix_in}{i + 1}") for i in range(m)] if m > 1 else [IN(prefix_in)]
    outs = [OUT(f"{prefix_out}{i + 1}") for i in range(q)] if q > 1 else [OUT(prefix_out)]
    return ins + outs


def _ss_portnames(ctx, A, B, C):
    m, q = B.shape[1], C.shape[0]
    ins = [f"input{i + 1}" for i in range(m)] if m > 1 else ["input"]
    outs = [f"output{i + 1}" for i in range(q)] if q > 1 else ["output"]
    return ins, outs


def _check_ss(ctx, A, B, C, D):
    n = A.shape[0]
    if A.shape[1] != n:
        ctx.error("A must be square")
    if B.shape[0] != n:
        ctx.error(f"B must have {n} rows")
    if C.shape[1] != n:
        ctx.error(f"C must have {n} columns")
    if D.shape == (0, 0) or D.shape == (1, 1) and D[0, 0] == 0 and (C.shape[0], B.shape[1]) != (1, 1):
        D = sp.zeros(C.shape[0], B.shape[1])
    if D.shape != (C.shape[0], B.shape[1]):
        ctx.error(f"D must be {C.shape[0]}x{B.shape[1]}")
    return D


@register("StateSpace", "State space (MIMO)", f"{SG}/Dynamic", _ss_ports,
          [ParamDef("A", "[-1]", "", "n x n", "matrix"), ParamDef("B", "[1]", "", "n x m", "matrix"),
           ParamDef("C", "[1]", "", "q x n", "matrix"), ParamDef("D", "[0]", "", "q x m", "matrix"),
           ParamDef("x_initial", "[]", "", "initial state (empty = zeros)", "matrix")],
          {"kind": "block", "text": "ẋ=Ax+Bu"})
def _ss(ctx):
    """dx/dt = A x + B u, y = C x + D u. Ports follow the sizes of B and C.
    Useful for observers: an observer is a state-space block with inputs [u; y]."""
    A, B, C, D = (ctx.Pmatrix(k) for k in "ABCD")
    D = _check_ss(ctx, A, B, C, D)
    x0txt = ctx.Pstr("x_initial").strip()
    x0 = list(ctx.Pmatrix("x_initial")) if x0txt and x0txt != "[]" else None
    ins, outs = _ss_portnames(ctx, A, B, C)
    _ss_equations(ctx, A, B, C, D, [ctx.inp(p) for p in ins], outs, x0)


def _mg_ports(p):
    r, c = ex.matrix_shape(p.get("K", "[1 1]"))
    r, c = max(1, r), max(1, c)
    ins = [IN(f"input{i + 1}") for i in range(c)] if c > 1 else [IN()]
    outs = [OUT(f"output{i + 1}") for i in range(r)] if r > 1 else [OUT()]
    return ins + outs


@register("MatrixGain", "Matrix gain (state feedback)", f"{SG}/Math", _mg_ports,
          [ParamDef("K", "[1 1]", "", "rows = outputs, columns = inputs", "matrix")],
          {"kind": "block", "text": "K·x"})
def _mg(ctx):
    """output = K * [input1; input2; ...]. Use with a state vector for u = -K x."""
    K = ctx.Pmatrix("K")
    r, c = K.shape
    ins = [f"input{i + 1}" for i in range(c)] if c > 1 else ["input"]
    outs = [f"output{i + 1}" for i in range(r)] if r > 1 else ["output"]
    u = sp.Matrix([ctx.inp(p) for p in ins])
    y = K * u
    for k, name in enumerate(outs):
        ctx.out(name, y[k])


@register("PID", "PID controller", f"{SG}/Control", [IN("error"), OUT()],
          [("Kp", "1", "", "proportional gain"), ("Ki", "0", "", "integral gain"),
           ("Kd", "0", "", "derivative gain"),
           ("tau_d", "0.001", "s", "derivative filter time constant (0 = pure derivative)")],
          {"kind": "block", "text": "PID"})
def _pid(ctx):
    """Parallel PID: Kp*e + Ki*∫e + Kd * s/(tau_d*s + 1) * e."""
    e = ctx.inp("error")
    xi = ctx.state("integral", 0, e)
    tau = ctx.Pval("tau_d")
    if tau > 0:
        xf = ctx.sym("filter")
        ctx.state("filter", 0, (e - xf) / ctx.P("tau_d"))
        d = (e - xf) / ctx.P("tau_d")
    else:
        d = ctx.deriv(e)
    ctx.out("output", ctx.P("Kp") * e + ctx.P("Ki") * xi + ctx.P("Kd") * d)


# --- discrete ------------------------------------------------------------------

TS = ParamDef("sample_time", "global", "s",
              "'global' uses the discrete-system setting in Run properties", "text")


@register("Sample", "Sample (A/D)", f"{SG}/Discrete", [IN(), OUT()], [TS],
          {"kind": "block", "text": "S/H"})
def _sample(ctx):
    """Samples the input at every sample time and holds it (analog → digital)."""
    y = ctx.discrete_block("sample", [ctx.inp("input")], 1, sp.zeros(0, 0), sp.zeros(0, 1),
                           sp.zeros(1, 0), sp.Matrix([[1]]))
    ctx.out("output", y[0])


@register("Hold", "Zero-order hold (D/A)", f"{SG}/Discrete", [IN(), OUT()], [],
          {"kind": "block", "text": "ZOH"})
def _hold(ctx):
    """Turns a discrete signal back into a continuous one (keeps the last value)."""
    ctx.out("output", ctx.inp("input"))


@register("UnitDelay", "Unit delay (1/z)", f"{SG}/Discrete", [IN(), OUT()],
          [TS, ("initial", "0", "", "")], {"kind": "block", "text": "1/z"})
def _ud(ctx):
    """Output is the input of the previous sample."""
    y = ctx.discrete_block("delay", [ctx.inp("input")], 1, sp.Matrix([[0]]), sp.Matrix([[1]]),
                           sp.Matrix([[1]]), sp.Matrix([[0]]), x0=[ctx.Pval("initial")])
    ctx.out("output", y[0])


@register("DiscreteTransferFunction", "Discrete transfer function (z)", f"{SG}/Discrete",
          [IN(), OUT()],
          [ParamDef("numerator", "[1]", "", "coefficients, highest power of z first", "matrix"),
           ParamDef("denominator", "[1 -0.5]", "", "coefficients, highest power of z first", "matrix"),
           TS],
          {"kind": "block", "text": "N(z)/D(z)"})
def _dtf(ctx):
    """Discrete linear transfer function num(z)/den(z), updated every sample time."""
    num = ctx.Pvector("numerator")
    den = ctx.Pvector("denominator")
    try:
        A, B, C, D = tf_to_ss(num, den)
    except ValueError as err:
        ctx.error(str(err))
    y = ctx.discrete_block("dtf", [ctx.inp("input")], 1, A, B, C, D)
    ctx.out("output", y[0])


@register("DiscreteStateSpace", "Discrete state space (MIMO)", f"{SG}/Discrete", _ss_ports,
          [ParamDef("A", "[0.5]", "", "", "matrix"), ParamDef("B", "[1]", "", "", "matrix"),
           ParamDef("C", "[1]", "", "", "matrix"), ParamDef("D", "[0]", "", "", "matrix"),
           ParamDef("x_initial", "[]", "", "", "matrix"), TS],
          {"kind": "block", "text": "x⁺=Ax+Bu"})
def _dss(ctx):
    """x[k+1] = A x[k] + B u[k], y[k] = C x[k] + D u[k]."""
    A, B, C, D = (ctx.Pmatrix(k) for k in "ABCD")
    D = _check_ss(ctx, A, B, C, D)
    x0txt = ctx.Pstr("x_initial").strip()
    x0 = [ctx.numeric(v) for v in ctx.Pmatrix("x_initial")] if x0txt and x0txt != "[]" else None
    ins, outs = _ss_portnames(ctx, A, B, C)
    y = ctx.discrete_block("dss", [ctx.inp(p) for p in ins], len(outs), A, B, C, D, x0=x0)
    for k, name in enumerate(outs):
        ctx.out(name, y[k])


# --- equation block --------------------------------------------------------

def _eq_ports(p):
    ins = [s.strip() for s in str(p.get("inputs", "")).split(",") if s.strip()]
    outs = [s.strip() for s in str(p.get("outputs", "")).split(",") if s.strip()]
    return [IN(n) for n in ins] + [OUT(n) for n in outs]


EQ_TEMPLATE = """parameters
    k = 1;          // a parameter
initialvalues
    x = 0;          // a state and its initial value
equations
    ddt(x) = -x + input;
    output = k * x;
"""


@register("EquationBlock", "Equation block (code)", f"{SG}/Code", _eq_ports,
          [ParamDef("inputs", "input", "", "comma separated input names", "text"),
           ParamDef("outputs", "output", "", "comma separated output names", "text"),
           ParamDef("code", EQ_TEMPLATE, "", "equations", "code")],
          {"kind": "block", "text": "eq"})
def _eqb(ctx):
    """Block described by equations (like a 20-sim SIDOPS submodel).

    Sections: ``parameters`` (name = value;), ``initialvalues`` (state = value;),
    ``variables`` (name;) and ``equations``.  In equations use ``ddt(x) = ...``
    for a state derivative and ``name = ...`` for outputs and helper variables.
    ``//`` and ``#`` start comments.  Functions: sin cos tan atan2 exp log sqrt
    abs sign min max limit(x,lo,hi) step(t0) ramp(t0); ``t`` is time."""
    from .eqlang import compile_equation_block
    compile_equation_block(ctx)


# ----------------------------------------------------------------------------
# interface ports of submodels

IF = "Interface"


@register("SignalInPort", "Signal input port", IF,
          [PortDef("outer", "in", side="left"), OUT("output", "right")], [],
          {"kind": "port", "text": "in"})
def _sip(ctx):
    """Input of a submodel: brings a signal from outside to the inside.

    When nothing is connected outside it becomes an external input (value 0 in
    simulation) that can be chosen as input for linearisation and code export."""
    if ctx.connected("outer"):
        ctx.out("output", ctx.inp("outer"))
    else:
        ctx.out("output", ctx.source("value", None, lambda t: 0.0, lambda t: 0.0, external=True))


@register("SignalOutPort", "Signal output port", IF,
          [IN("input", "left", optional=True), PortDef("outer", "out", side="right")], [],
          {"kind": "port", "text": "out"})
def _sop(ctx):
    """Output of a submodel (0 when nothing inside drives it)."""
    ctx.out("outer", ctx.inp("input"))


@register("BondPort", "Power port (bond graph)", IF,
          [BOND("outer", "left"), BOND("inner", "right")], [], {"kind": "port", "text": "⇀"})
def _bport(ctx):
    """Bond-graph power port of a submodel (power flows from outer to inner)."""
    e1, f1 = ctx.bond("outer")
    e2, f2 = ctx.bond("inner")
    ctx.eq(e1, e2)
    ctx.eq(f1, -f2)


def _term_port(dom):
    @register(f"{dom.capitalize()}Port", f"{dom.capitalize()} port", IF,
              [TERM("outer", dom, "left"), TERM("inner", dom, "right")], [],
              {"kind": "port", "text": dom[0].upper()})
    def _g(ctx):
        va, ta = ctx.term("outer")
        vb, tb = ctx.term("inner")
        ctx.eq(va, vb)
        ctx.eq(ta + tb, 0)
    _g.__doc__ = f"{dom.capitalize()} connection point of a submodel."


for _d in ("electric", "rotation", "translation"):
    _term_port(_d)

INTERFACE_TYPES = {"SignalInPort", "SignalOutPort", "BondPort",
                   "ElectricPort", "RotationPort", "TranslationPort"}

# The submodel type itself is handled by the model/compiler code.
SUBMODEL = "Submodel"


# SIDOPS (20-sim import) element type registers itself
from . import sidops  # noqa: E402,F401
