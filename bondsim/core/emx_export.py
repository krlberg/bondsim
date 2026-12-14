"""Export a Bondsim model as a 20-sim model (.emx).

A 20-sim model file is XML with the model in SIDOPS text, and every library element in it
carries its own equations.  So every Bondsim part is written as a 20-sim element with
SIDOPS equations that do exactly what the Bondsim part does; submodels become 20-sim
submodels (several implementations become 20-sim "specifications"), bond-graph junctions
become 20-sim junctions and a signal that goes to several inputs gets a 20-sim splitter.

Directions: in 20-sim every power port has a direction (in/out) and a bond must point from
an 'out' port to an 'in' port.  The elements written here take the direction of the bond
they are connected to and use the matching sign of the flow, so any drawn bond direction
works.  Elements imported from 20-sim keep their declared directions, and the bonds to them
are turned to match.

Iconic diagram parts get one port per terminal ('electric psi', 'rotation psi',
'translation psi'), with the potential/velocity and the current/torque/force into the part.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import sympy as sp

from .. import __version__
from . import expr as ex
from . import library as lib
from . import model as mdl
from . import sidops

DOM = {"electric": ("u", "i"), "rotation": ("omega", "T"), "translation": ("v", "F")}
NL = "\r\n"

# names that are fine in a 20-sim parameter value / expression
_SIDOPS_FUNCS = {"sin", "cos", "tan", "asin", "acos", "atan", "atan2", "arcsin", "arccos", "arctan",
                 "sinh", "cosh", "tanh", "exp", "log", "log10", "sqrt", "abs", "sign", "min", "max",
                 "floor", "ceil", "limit", "pi", "time", "e", "int", "ddt", "if", "then", "else", "end",
                 "and", "or", "not", "true", "false"}
_RENAME_FUNCS = {"ln": "log", "sgn": "sign", "arcsin": "asin", "arccos": "acos", "arctan": "atan",
                 "sat": "limit", "ceiling": "ceil"}


class ExportError(ValueError):
    pass


@dataclass
class ExportReport:
    warnings: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)

    def count(self, key):
        self.counts[key] = self.counts.get(key, 0) + 1


def _ident(name: str) -> str:
    s = re.sub(r"\W", "_", str(name), flags=re.ASCII) or "x"
    return s if not s[0].isdigit() else "_" + s


def _num(v) -> str:
    v = float(v)
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return f"{v:.12g}"


def to_sidops_expr(text: str) -> str:
    """Bondsim expression syntax -> SIDOPS (t -> time, ** -> ^, a few function names)."""
    s = str(text).strip()
    s = s.replace("**", "^")
    s = re.sub(r"(?<![\w.])t(?![\w(])", "time", s)
    for a, b in _RENAME_FUNCS.items():
        s = re.sub(rf"(?<![\w.]){a}\s*\(", f"{b}(", s)
    return s


def _names_in(text: str) -> set:
    return set(re.findall(r"(?<![\w.])([A-Za-z_]\w*)(?!\w)", text)) - _SIDOPS_FUNCS


# ----------------------------------------------------------------------------
# element description

@dataclass
class Elem:
    """One 20-sim element: ports, parameters, variables and equations."""
    type_name: str
    ports: list = field(default_factory=list)          # SIDOPS port declarations (without ';')
    restrictions: list = field(default_factory=list)
    params: list = field(default_factory=list)         # (name, value text, unit)
    globals_: list = field(default_factory=list)       # global parameter names used
    variables: list = field(default_factory=list)
    equations: list = field(default_factory=list)
    knot: bool = False
    label: str = ""
    shape: str = "text"          # 'text' | 'block' | 'round'
    raw_code: str | None = None  # for imported SIDOPS elements: the code as is


class _Inst:
    """What a part generator may ask about the part it writes."""

    def __init__(self, exp, comp, dg, path, values):
        self.exp, self.comp, self.dg, self.path = exp, comp, dg, path
        self._values = values
        self.ct = lib.get(comp.type) if comp.type in lib.REGISTRY else None
        self.e = None

    # -- connections
    def connected(self, port) -> bool:
        return bool(self.dg.connections_of(self.comp.id, port))

    def bond_dir(self, port) -> str:
        return self.exp.port_dir.get((self.comp.id, port), "in")

    def fin(self, port) -> str:
        """Flow into the part at a bond port, as a SIDOPS expression."""
        return f"{port}.f" if self.bond_dir(port) == "in" else f"(-{port}.f)"

    def set_flow_in(self, port, value) -> str:
        """Equation 'flow into the part = value'."""
        return f"{port}.f = {value};" if self.bond_dir(port) == "in" else f"{port}.f = -({value});"

    def set_flow_out(self, port, value) -> str:
        return f"{port}.f = {value};" if self.bond_dir(port) == "out" else f"{port}.f = -({value});"

    # -- parameters
    def text(self, name) -> str:
        if name in self.comp.params:
            return str(self.comp.params[name])
        if self.ct is not None:
            for pd in self.ct.params:
                if pd.name == name:
                    return str(pd.default)
        return ""

    def value(self, name) -> float | None:
        key = f"{self.path}.{name}"
        if key in self._values:
            return float(self._values[key])
        try:
            v = ex.parse(self.text(name), {})
            return float(v)
        except Exception:  # noqa: BLE001
            return None

    def param(self, name, unit=None, as_name=None) -> str:
        """Declare Bondsim parameter ``name`` and return its SIDOPS name."""
        sname = as_name or name
        txt = self.text(name)
        if unit is None and self.ct is not None:
            unit = next((pd.unit for pd in self.ct.params if pd.name == name), "")
        value = self.exp.param_text(txt, self.value(name), self, name)
        self.e.params.append((sname, value, unit or ""))
        return sname

    def matrix(self, name):
        txt = self.text(name).strip()
        if not txt or txt == "[]":
            return None
        key = f"{self.path}.{name}"
        try:
            scope = {k.split(".")[-1]: sp.Float(v) for k, v in self._values.items()}
            return ex.parse_matrix(txt, scope)
        except Exception as err:  # noqa: BLE001
            raise ExportError(f"{self.path}: cannot read matrix {name} = {txt} ({err}) [{key}]") from None


# ----------------------------------------------------------------------------
# part generators: comp type -> function(inst) filling inst.e

GEN = {}


def gen(*keys):
    def deco(fn):
        for k in keys:
            GEN[k] = fn
        return fn
    return deco


def _bg_port(i: _Inst, port: str) -> str:
    return f"power {i.bond_dir(port)} {port}"


@gen("Se", "Sf", "MSe", "MSf")
def _g_sources(i: _Inst):
    e = i.e
    e.ports.append(_bg_port(i, "p"))
    t = i.comp.type
    if t in ("Se", "MSe"):
        e.restrictions.append("causality fixed out p")
        val = i.param("effort") if t == "Se" else "effort"
        e.equations.append(f"p.e = {val};")
    else:
        e.restrictions.append("causality fixed in p")
        val = i.param("flow") if t == "Sf" else "flow"
        e.equations.append(i.set_flow_out("p", val))
    if t.startswith("M"):
        e.ports.append(f"signal in {'effort' if t == 'MSe' else 'flow'}")


@gen("R")
def _g_r(i):
    i.e.ports.append(_bg_port(i, "p"))
    r = i.param("r")
    i.e.equations.append(f"p.e = {r} * {i.fin('p')};")


@gen("C")
def _g_c(i):
    e = i.e
    e.ports.append(_bg_port(i, "p"))
    e.restrictions.append("causality preferred out p")
    c, q0 = i.param("c"), i.param("q_initial")
    e.variables.append("state")
    e.equations += [f"state = int ({i.fin('p')}, {q0});", f"p.e = state / {c};"]


@gen("I")
def _g_i(i):
    e = i.e
    e.ports.append(_bg_port(i, "p"))
    e.restrictions.append("causality preferred in p")
    m, p0 = i.param("i"), i.param("p_initial")
    e.variables.append("state")
    e.equations += ["state = int (p.e, " + p0 + ");", i.set_flow_in("p", f"state / {m}")]


@gen("TF", "GY", "MTF", "MGY")
def _g_tfgy(i):
    e = i.e
    t = i.comp.type
    e.ports += [_bg_port(i, "p1"), _bg_port(i, "p2")]
    r = i.param("r") if t in ("TF", "GY") else "r"
    if t.startswith("M"):
        e.ports.append("signal in r")
    fout2 = "p2.f" if i.bond_dir("p2") == "out" else "(-p2.f)"
    if t.endswith("TF"):
        e.restrictions.append("causality constraint not_equal p1 p2")
        e.equations += [f"p1.e = {r} * p2.e;", i.set_flow_out("p2", f"{r} * {i.fin('p1')}")]
    else:
        e.restrictions.append("causality constraint equal p1 p2")
        e.equations += [f"p1.e = {r} * {fout2};", f"p2.e = {r} * {i.fin('p1')};"]


@gen("One", "Zero")
def _g_junction(i):
    e = i.e
    e.knot = True
    e.shape = "round"
    if i.comp.type == "One":
        e.type_name, e.label = "OneJunction", "1"
        e.ports += ["power knot duplicatable none p [1]", "signal knot out flow [1]"]
        e.restrictions.append("causality constraint one_out p")
        e.equations += ["sum (direct (p.e)) = 0;", "equal (collect (p.f));", "flow = first (p.f);"]
    else:
        e.type_name, e.label = "ZeroJunction", "0"
        e.ports += ["power knot duplicatable none p [1]", "signal knot out effort [1]"]
        e.restrictions.append("causality constraint one_in p")
        e.equations += ["equal (collect (p.e));", "sum (direct (p.f)) = 0;", "effort = first (p.e);"]


@gen("De", "Df", "Dq")
def _g_sensors(i):
    e = i.e
    e.ports.append(_bg_port(i, "p"))
    t = i.comp.type
    if t == "De":
        e.ports.append("signal out effort")
        e.equations += ["p.f = 0;", "effort = p.e;"]
    elif t == "Df":
        e.ports.append("signal out flow")
        e.equations += ["p.e = 0;", f"flow = {i.fin('p')};"]
    else:
        e.ports.append("signal out q")
        q0 = i.param("q_initial")
        e.equations += ["p.e = 0;", f"q = int ({i.fin('p')}, {q0});"]


# --- iconic -----------------------------------------------------------------

def _term(i, port, dom, dup=False):
    i.e.ports.append(f"{dom} psi{' duplicatable' if dup else ''} {i.bond_dir(port)} {port}")


def _th(i, port, dom):
    """Current/torque/force into the part at ``port``."""
    t = DOM[dom][1]
    return f"{port}.{t}" if i.bond_dir(port) == "in" else f"(-{port}.{t})"


def _set_th(i, port, dom, value):
    """Equation 'current/torque/force into the part at port = value'."""
    t = DOM[dom][1]
    return f"{port}.{t} = {value};" if i.bond_dir(port) == "in" else f"{port}.{t} = -({value});"


def _two(i, dom, a="p", b="n", optional=False):
    """Declares the terminals; returns the across difference (a minus b)."""
    across = DOM[dom][0]
    _term(i, a, dom)
    if optional and not i.connected(b):
        return f"{a}.{across}"
    _term(i, b, dom)
    i.e.equations.append(_set_th(i, b, dom, f"-{_th(i, a, dom)}"))
    return f"({a}.{across} - {b}.{across})"


def _sig_or_param(i, sig, unit=None):
    if i.connected(sig):
        i.e.ports.append(f"signal in {sig}")
        return sig
    return i.param(sig, unit)


@gen("VoltageSource", "CurrentSource")
def _g_esrc(i):
    e = i.e
    u = _two(i, "electric")
    if i.comp.type == "VoltageSource":
        v = _sig_or_param(i, "V")
        e.equations.append(f"p.u = n.u + {v};")
    else:
        v = _sig_or_param(i, "I")
        e.equations.append(_set_th(i, "p", "electric", f"-{v}"))
    e.variables += ["voltage", "current"]
    e.equations += [f"voltage = {u};", f"current = -{_th(i, 'p', 'electric')};"]


@gen("Resistor")
def _g_res(i):
    u = _two(i, "electric")
    R = i.param("R")
    i.e.equations.append(_set_th(i, "p", "electric", f"{u} / {R}"))


@gen("Inductor")
def _g_ind(i):
    u = _two(i, "electric")
    L, i0 = i.param("L"), i.param("i_initial")
    i.e.variables.append("flux")
    i.e.equations += [f"flux = int ({u}, {L} * {i0});", _set_th(i, "p", "electric", f"flux / {L}")]


@gen("Capacitor")
def _g_cap(i):
    _two(i, "electric")
    C, u0 = i.param("C"), i.param("u_initial")
    i.e.variables.append("charge")
    i.e.equations += [f"charge = int ({_th(i, 'p', 'electric')}, {C} * {u0});",
                      f"p.u = n.u + charge / {C};"]


@gen("Ground")
def _g_gnd(i):
    _term(i, "p", "electric", dup=True)
    i.e.equations.append("p.u = 0;")


@gen("VoltageSensor", "CurrentSensor")
def _g_esens(i):
    u = _two(i, "electric")
    if i.comp.type == "VoltageSensor":
        i.e.ports.append("signal out u")
        i.e.equations += [_set_th(i, "p", "electric", "0"), f"u = {u};"]
    else:
        i.e.ports.append("signal out i")
        i.e.equations += ["p.u = n.u;", f"i = {_th(i, 'p', 'electric')};"]


@gen("DCMotor")
def _g_motor(i):
    e = i.e
    _two(i, "electric")
    _term(i, "shaft", "rotation")
    k = i.param("k")
    cur = _th(i, "p", "electric")
    if i.connected("housing"):
        _term(i, "housing", "rotation")
        e.equations += [f"p.u = n.u + {k} * (shaft.omega - housing.omega);",
                        _set_th(i, "housing", "rotation", f"{k} * {cur}")]
    else:
        e.equations.append(f"p.u = n.u + {k} * shaft.omega;")
    e.equations.append(_set_th(i, "shaft", "rotation", f"-{k} * {cur}"))


def _mech(i):
    return "rotation" if lib.get(i.comp.type).category.endswith("Rotation") else "translation"


@gen("Inertia", "Mass")
def _g_mass(i):
    dom = "rotation" if i.comp.type == "Inertia" else "translation"
    w = DOM[dom][0]
    pname = "J" if dom == "rotation" else "m"
    _term(i, "a", dom)
    m, w0 = i.param(pname), i.param(f"{w}_initial")
    tot = _th(i, "a", dom)
    if i.connected("b"):
        _term(i, "b", dom)
        i.e.equations.append(f"b.{w} = a.{w};")
        tot = f"{tot} + {_th(i, 'b', dom)}"
    i.e.variables.append("momentum")
    i.e.equations += [f"momentum = int ({tot}, {m} * {w0});", f"a.{w} = momentum / {m};"]


@gen("RotationalDamper", "Damper", "RotationalSpring", "Spring")
def _g_dampspring(i):
    dom = _mech(i)
    dv = _two(i, dom, "a", "b", optional=True)
    if "Damper" in i.comp.type:
        d = i.param("d")
        i.e.equations.append(_set_th(i, "a", dom, f"{d} * {dv}"))
    else:
        k, x0 = i.param("k"), i.param("x_initial")
        i.e.variables.append("deflection")
        i.e.equations += [f"deflection = int ({dv}, {x0});", _set_th(i, "a", dom, f"{k} * deflection")]


@gen("TorqueSource", "ForceSource", "AngularVelocitySource", "VelocitySource")
def _g_msrc(i):
    dom = _mech(i)
    w, tq = DOM[dom]
    _two(i, dom, "a", "ref", optional=True)
    if i.comp.type in ("TorqueSource", "ForceSource"):
        v = _sig_or_param(i, tq)
        i.e.equations.append(_set_th(i, "a", dom, f"-{v}"))
    else:
        v = _sig_or_param(i, w)
        i.e.equations.append(f"a.{w} = {v}" + (f" + ref.{w};" if i.connected("ref") else ";"))


@gen("FixedRotation", "Fixed")
def _g_fixed(i):
    dom = "rotation" if i.comp.type == "FixedRotation" else "translation"
    _term(i, "a", dom, dup=True)
    i.e.equations.append(f"a.{DOM[dom][0]} = 0;")


@gen("RotPositionSensor", "PositionSensor", "RotVelocitySensor", "VelocitySensor",
     "RotEffortSensor", "ForceSensor")
def _g_msens(i):
    dom = _mech(i)
    w, tq = DOM[dom]
    t = i.comp.type
    if "Position" in t:
        pos = "phi" if dom == "rotation" else "x"
        _term(i, "a", dom)
        i.e.ports.append(f"signal out {pos}")
        p0 = i.param(f"{pos}_initial")
        i.e.equations += [_set_th(i, "a", dom, "0"), f"{pos} = int (a.{w}, {p0});"]
    elif "Velocity" in t:
        _term(i, "a", dom)
        i.e.ports.append(f"signal out {w}")
        i.e.equations += [_set_th(i, "a", dom, "0"), f"{w} = a.{w};"]
    else:
        _two(i, dom, "a", "b")
        i.e.ports.append(f"signal out {tq}")
        i.e.equations += [f"a.{w} = b.{w};", f"{tq} = {_th(i, 'a', dom)};"]


@gen("Gearbox")
def _g_gear(i):
    _term(i, "a", "rotation")
    _term(i, "b", "rotation")
    n = i.param("n")
    i.e.equations += [f"a.omega = {n} * b.omega;",
                      _set_th(i, "b", "rotation", f"-{n} * {_th(i, 'a', 'rotation')}")]


@gen("Wheel")
def _g_wheel(i):
    _term(i, "a", "rotation")
    _term(i, "b", "translation")
    r = i.param("r")
    i.e.equations += [f"b.v = {r} * a.omega;",
                      _set_th(i, "a", "rotation", f"-{r} * {_th(i, 'b', 'translation')}")]


# --- signal blocks ----------------------------------------------------------

def _blk(i, ins=("input",), outs=("output",)):
    i.e.shape = "block"
    i.e.ports += [f"signal in {n}" for n in ins] + [f"signal out {n}" for n in outs]


@gen("Constant", "Step", "Ramp", "Sine", "Pulse")
def _g_src(i):
    _blk(i, ())
    t = i.comp.type
    e = i.e
    P = i.param
    if t == "Constant":
        e.equations.append(f"output = {P('value')};")
    elif t == "Step":
        a, t0, y0 = P("amplitude"), P("start_time"), P("initial")
        e.equations.append(f"output = if time >= {t0} then {y0} + {a} else {y0} end;")
    elif t == "Ramp":
        s, t0, y0 = P("slope"), P("start_time"), P("initial")
        e.equations.append(f"output = {y0} + {s} * max (time - {t0}, 0);")
    elif t == "Sine":
        a, f, ph, off, t0 = (P(n) for n in ("amplitude", "frequency", "phase", "offset", "start_time"))
        e.variables.append("on")
        e.equations += [f"on = if time >= {t0} then 1 else 0 end;",
                        f"output = {off} + on * {a} * sin (2 * pi * {f} * (time - {t0}) + {ph});"]
    else:
        a, t0, t1 = P("amplitude"), P("start_time"), P("stop_time")
        e.variables += ["started", "stopped"]
        e.equations += [f"started = if time >= {t0} then 1 else 0 end;",
                        f"stopped = if time >= {t1} then 1 else 0 end;",
                        f"output = {a} * (started - stopped);"]


@gen("WaveGenerator")
def _g_wave(i):
    _blk(i, ())
    shape = i.text("shape").strip().lower()
    a, f, off = i.param("amplitude"), i.param("frequency"), i.param("offset")
    e = i.e
    if shape == "sine":
        e.equations.append(f"output = {off} + {a} * sin (2 * pi * {f} * time);")
        return
    e.variables.append("phase")
    e.equations.append(f"phase = {f} * time - floor ({f} * time);")
    if shape == "triangle":
        e.equations.append(f"output = {off} + {a} * (1 - 4 * abs (phase - 0.5));")
    elif shape == "sawtooth":
        e.equations.append(f"output = {off} + {a} * (2 * phase - 1);")
    else:
        e.variables.append("level")
        e.equations += ["level = if phase < 0.5 then 1 else -1 end;", f"output = {off} + {a} * level;"]


@gen("Noise", "DataFromFile")
def _g_unsupported_src(i):
    _blk(i, ())
    if i.comp.type == "Noise":
        mean = i.param("mean")
        i.e.equations.append(f"output = {mean};")
        i.exp.warn(f"{i.path}: noise is exported as its mean value; use a 20-sim noise block instead")
    else:
        i.e.equations.append("output = 0;")
        i.exp.warn(f"{i.path}: 'Data from file' is exported as 0; use a 20-sim 'DataFromFile' block "
                   f"(file: {i.text('file')})")


@gen("Gain")
def _g_gain(i):
    _blk(i)
    i.e.equations.append(f"output = {i.param('K')} * input;")


@gen("Sum")
def _g_sum(i):
    signs = re.sub(r"[^+-]", "", i.text("signs")) or "+"
    ins = [f"input{k + 1}" for k in range(len(signs))]
    _blk(i, ins)
    terms = " ".join(f"{s} {n}" for s, n in zip(signs, ins)).lstrip("+ ").strip()
    i.e.equations.append(f"output = {terms};")


def _ninputs(i):
    try:
        return min(lib.MAX_INPUTS, max(1, int(float(i.text("inputs") or "2"))))
    except ValueError:
        return 2


@gen("Product")
def _g_prod(i):
    ins = [f"input{k + 1}" for k in range(_ninputs(i))]
    _blk(i, ins)
    i.e.equations.append("output = " + " * ".join(ins) + ";")


@gen("Divide")
def _g_div(i):
    _blk(i, ("numerator", "denominator"))
    i.e.equations.append("output = numerator / denominator;")


@gen("Expression")
def _g_expr(i):
    n = _ninputs(i)
    ins = [f"input{k + 1}" for k in range(n)]
    _blk(i, ins)
    s = to_sidops_expr(i.text("expression"))
    if n == 1:
        s = re.sub(r"(?<![\w.])(u|input)(?![\w(])", "input1", s)
    unknown = _names_in(s) - set(ins)
    glob = unknown & set(i.exp.globals)
    i.e.globals_ += sorted(glob)
    unknown -= glob
    if unknown:
        i.exp.warn(f"{i.path}: expression uses {', '.join(sorted(unknown))}; check that 20-sim knows them")
    i.e.equations.append(f"output = {s};")


@gen("Limiter")
def _g_lim(i):
    _blk(i)
    i.e.equations.append(f"output = limit (input, {i.param('minimum')}, {i.param('maximum')});")


@gen("DeadZone")
def _g_dz(i):
    _blk(i)
    w = i.param("width")
    i.e.variables += ["above", "below"]
    i.e.equations += [f"above = if input > {w} then input - {w} else 0 end;",
                      f"below = if input < -{w} then input + {w} else 0 end;",
                      "output = above + below;"]


@gen("Abs")
def _g_abs(i):
    _blk(i)
    i.e.equations.append("output = abs (input);")


@gen("Switch")
def _g_switch(i):
    _blk(i, ("input1", "control", "input2"))
    th = i.param("threshold")
    i.e.equations.append(f"output = if control > {th} then input1 else input2 end;")


@gen("Integrator")
def _g_int(i):
    _blk(i)
    i.e.equations.append(f"output = int (input, {i.param('initial')});")


@gen("Differentiator")
def _g_diff(i):
    _blk(i)
    i.e.equations.append("output = ddt (input);")


@gen("FirstOrderLowPass")
def _g_lpf(i):
    _blk(i)
    tau, y0 = i.param("tau"), i.param("initial")
    i.e.variables.append("state")
    i.e.equations += [f"state = int ((input - state) / {tau}, {y0});", "output = state;"]


def _lin(coefs, names):
    """'a*x1 + b*x2 ...' with numeric coefficients (None when all are zero)."""
    terms = []
    for c, n in zip(coefs, names):
        c = float(c)
        if c == 0:
            continue
        if c == 1:
            terms.append(f"+ {n}")
        elif c == -1:
            terms.append(f"- {n}")
        else:
            terms.append(f"{'-' if c < 0 else '+'} {_num(abs(c))} * {n}")
    if not terms:
        return "0"
    s = " ".join(terms)
    return s[2:] if s.startswith("+ ") else "-" + s[2:] if s.startswith("- ") else s


def _ss(i, A, B, C, D, ins, outs, x0=None):
    n = A.shape[0]
    xs = [f"x{k + 1}" for k in range(n)]
    i.e.variables += xs
    for k in range(n):
        der = _lin(list(A.row(k)) + list(B.row(k)), xs + ins)
        init = _num(x0[k]) if x0 is not None else "0"
        i.e.equations.append(f"x{k + 1} = int ({der}, {init});")
    for k, o in enumerate(outs):
        i.e.equations.append(f"{o} = {_lin(list(C.row(k)) + list(D.row(k)), xs + ins)};")


@gen("TransferFunction")
def _g_tf(i):
    _blk(i)
    num, den = i.matrix("numerator"), i.matrix("denominator")
    A, B, C, D = lib.tf_to_ss([float(v) for v in num], [float(v) for v in den])
    _ss(i, A, B, C, D, ["input"], ["output"])


def _ss_names(B, C):
    m, q = B.shape[1], C.shape[0]
    ins = [f"input{k + 1}" for k in range(m)] if m > 1 else ["input"]
    outs = [f"output{k + 1}" for k in range(q)] if q > 1 else ["output"]
    return ins, outs


@gen("StateSpace")
def _g_ssb(i):
    A, B, C, D = (i.matrix(k) for k in "ABCD")
    if D is None or D.shape != (C.shape[0], B.shape[1]):
        D = sp.zeros(C.shape[0], B.shape[1])
    ins, outs = _ss_names(B, C)
    _blk(i, ins, outs)
    x0 = i.matrix("x_initial")
    _ss(i, A, B, C, D, ins, outs, list(x0) if x0 is not None else None)


@gen("MatrixGain")
def _g_mg(i):
    K = i.matrix("K")
    r, c = K.shape
    ins = [f"input{k + 1}" for k in range(c)] if c > 1 else ["input"]
    outs = [f"output{k + 1}" for k in range(r)] if r > 1 else ["output"]
    _blk(i, ins, outs)
    for k, o in enumerate(outs):
        i.e.equations.append(f"{o} = {_lin(list(K.row(k)), ins)};")


@gen("PID")
def _g_pid(i):
    _blk(i, ("error",))
    kp, ki, kd = i.param("Kp"), i.param("Ki"), i.param("Kd")
    tau = i.value("tau_d") or 0.0
    i.e.variables.append("integral")
    i.e.equations.append("integral = int (error, 0);")
    if tau > 0:
        td = i.param("tau_d")
        i.e.variables.append("filter")
        i.e.equations += [f"filter = int ((error - filter) / {td}, 0);",
                          f"output = {kp} * error + {ki} * integral + {kd} * (error - filter) / {td};"]
    else:
        i.e.equations.append(f"output = {kp} * error + {ki} * integral + {kd} * ddt (error);")


@gen("Sample", "Hold", "UnitDelay", "DiscreteTransferFunction", "DiscreteStateSpace")
def _g_discrete(i):
    t = i.comp.type
    if t == "DiscreteStateSpace":
        B, C = i.matrix("B"), i.matrix("C")
        ins, outs = _ss_names(B, C)
    else:
        ins, outs = ["input"], ["output"]
    _blk(i, ins, outs)
    if t == "Hold":
        i.e.equations.append("output = input;")
        return
    if t == "Sample":
        i.e.equations.append("output = input;")
        i.exp.warn(f"{i.path}: the sampler is exported as a direct connection (continuous); "
                   f"use a 20-sim discrete block for sampling")
        return
    for o in outs:
        i.e.equations.append(f"{o} = 0;")
    i.exp.warn(f"{i.path}: discrete block '{t}' is not exported (its output is 0); "
               f"use the matching 20-sim discrete block")


@gen("EquationBlock")
def _g_eqblock(i):
    from .eqlang import split_sections
    ins = [s.strip() for s in i.text("inputs").split(",") if s.strip()]
    outs = [s.strip() for s in i.text("outputs").split(",") if s.strip()]
    _blk(i, ins, outs)
    sec = split_sections(i.text("code"))
    e = i.e
    local = set()
    for st in sec["parameters"]:
        name, _, val = st.partition("=")
        name = name.strip()
        if name:
            override = i.comp.params.get(name)
            txt = str(override) if override is not None else (val.strip() or "0")
            e.params.append((name, i.exp.param_text(txt, i.value(name), i, name), ""))
            local.add(name)
    states = {}
    for st in sec["initialvalues"]:
        name, _, val = st.partition("=")
        if name.strip():
            states[name.strip()] = to_sidops_expr(val.strip() or "0")
    for st in sec["variables"]:
        name = st.split("=")[0].strip()
        if name and name not in ins + outs:
            e.variables.append(name)
    for st in sec["equations"]:
        lhs, _, rhs = st.partition("=")
        lhs, rhs = lhs.strip(), to_sidops_expr(rhs)
        m = re.fullmatch(r"ddt\s*\(\s*(\w+)\s*\)", lhs)
        if m:
            s = m.group(1)
            if s not in e.variables and s not in outs:
                e.variables.append(s)
            e.equations.append(f"{s} = int ({rhs}, {states.get(s, '0')});")
        else:
            if re.fullmatch(r"[A-Za-z_]\w*", lhs) and lhs not in ins + outs + e.variables + list(local):
                e.variables.append(lhs)
            e.equations.append(f"{to_sidops_expr(lhs)} = {rhs};")


# ----------------------------------------------------------------------------
# writer

_LABELS = {
    "VoltageSource": "U", "CurrentSource": "I", "Resistor": "R", "Inductor": "L", "Capacitor": "C",
    "Ground": "GND", "VoltageSensor": "V", "CurrentSensor": "A", "DCMotor": "M", "Inertia": "J",
    "Mass": "m", "RotationalDamper": "d", "Damper": "d", "RotationalSpring": "k", "Spring": "k",
    "TorqueSource": "T", "ForceSource": "F", "AngularVelocitySource": "w", "VelocitySource": "v",
    "FixedRotation": "fix", "Fixed": "fix", "RotPositionSensor": "phi", "PositionSensor": "x",
    "RotVelocitySensor": "w", "VelocitySensor": "v", "RotEffortSensor": "T", "ForceSensor": "F",
    "Gearbox": "n", "Wheel": "r", "Constant": "C", "Step": "step", "Ramp": "ramp", "Sine": "sin",
    "Pulse": "pulse", "WaveGenerator": "wave", "Noise": "noise", "DataFromFile": "file", "Gain": "K",
    "Sum": "+-", "Product": "x", "Divide": "/", "Expression": "f(u)", "Limiter": "lim",
    "DeadZone": "dz", "Abs": "|u|", "Switch": "sw", "Integrator": "1/s", "Differentiator": "s",
    "FirstOrderLowPass": "LPF", "TransferFunction": "H(s)", "StateSpace": "ABCD", "MatrixGain": "K",
    "PID": "PID", "Sample": "S", "Hold": "ZOH", "UnitDelay": "1/z", "DiscreteTransferFunction": "H(z)",
    "DiscreteStateSpace": "ABCD", "EquationBlock": "eq",
}


def _desc(main=False):
    return ("description '<Information><Description><Version>5.1</Version><IsMainModel>"
            f"{0 if main else 1}</IsMainModel><KeepParameterValues>False</KeepParameterValues>"
            "<AllowLibraryUpdate>False</AllowLibraryUpdate></Description></Information>';")


class Exporter:
    def __init__(self, project: mdl.Project):
        self.project = project
        self.report = ExportReport()
        self.port_dir: dict = {}          # (comp id, port) -> 'in' | 'out' (bond ports)
        self.globals = {g.get("name"): g for g in project.globals or []}
        self.global_defined: set = set()
        self._values = {}
        try:
            from .compiler import compile_project
            cm = compile_project(project)
            self._values = dict(cm.param_values_default)
        except Exception as err:  # noqa: BLE001
            self.warn(f"the model does not compile ({err}); parameter values are written as typed")

    def warn(self, text):
        if text not in self.report.warnings:
            self.report.warnings.append(text)

    # -- parameters
    def param_text(self, txt, value, inst, name) -> str:
        s = to_sidops_expr(txt)
        names = _names_in(s)
        if not names:
            try:
                float(ex.parse(txt, {}))
                return s
            except Exception:  # noqa: BLE001
                pass
        if names and names <= set(self.globals):
            inst.e.globals_ += sorted(names - set(inst.e.globals_))
            return s
        if value is not None and math.isfinite(value):
            return _num(value)
        self.warn(f"{inst.path}.{name}: could not evaluate '{txt}'; written as is")
        return s

    def _global_decls(self, names) -> list:
        out = []
        for g in names:
            if g in self.global_defined:
                out.append(f"real global {g};")
                continue
            self.global_defined.add(g)
            txt = str(self.globals[g].get("value", "0"))
            val = self._values.get(g)
            gtxt = to_sidops_expr(txt) if not _names_in(to_sidops_expr(txt)) else (
                _num(val) if val is not None else to_sidops_expr(txt))
            unit = self.globals[g].get("unit") or ""
            out.append(f"real global {g} = {gtxt}" + (f" {{{unit}}}" if unit else "") + ";")
        return out

    # -- directions of bonds
    def _fixed_dirs(self, comp) -> dict:
        """Ports with a direction that cannot change (imported SIDOPS elements)."""
        if comp.type != "Sidops":
            return {}
        return {d["name"]: d["dir"] for d in sidops.parse_port_decls(comp.params.get("ports", ""))
                if d["kind"] == "power"}

    def _inner_pref(self, sub: mdl.Component) -> dict:
        """Submodel bond ports whose direction is fixed by what is inside: port -> dir."""
        out = {}
        dg = sub.active_diagram()
        for c in dg.components.values():
            if c.type != "BondPort":
                continue
            for cn in dg.connections_of(c.id, "inner"):
                other = cn.other(c.id)
                oc = dg.components[other[0]]
                d = self._fixed_dirs(oc).get(other[1])
                if d is None and oc.is_submodel:
                    d = self._inner_pref(oc).get(other[1])
                if d is not None:
                    # an inner element taking power in means power comes into the submodel
                    out[c.name] = d
        return out

    def _orient(self, dg: mdl.Diagram, own_ports: dict):
        """Decide bond directions of one diagram. own_ports: this level's interface BondPort
        name -> direction of the submodel port (fixed by the level above)."""
        for cn in dg.connections:
            if mdl.connection_kind(dg, cn) != "bond":
                continue
            ends = [cn.src, cn.dst]
            want = None      # index of the end that must be 'out'
            for k, (cid, port) in enumerate(ends):
                c = dg.components[cid]
                d = None
                if c.type == "BondPort":
                    pd = own_ports.get(c.name)
                    if pd is not None:          # plug: power 'in' means it flows from the plug inwards
                        d = "out" if pd == "in" else "in"
                elif c.type == "Sidops":
                    d = self._fixed_dirs(c).get(port)
                elif c.is_submodel:
                    d = self._inner_pref(c).get(port)
                if d is not None:
                    w = k if d == "out" else 1 - k
                    if want is not None and want != w:
                        self.warn(f"bond between {dg.components[cn.src[0]].name}.{cn.src[1]} and "
                                  f"{dg.components[cn.dst[0]].name}.{cn.dst[1]}: both ends have a fixed "
                                  f"direction that do not match")
                    want = w if want is None else want
            if want is None:
                want = 0
            a, b = ends[want], ends[1 - want]
            self.port_dir[a] = "out"
            self.port_dir[b] = "in"
            self._bond_order[cn.id] = (a, b)

    # -- writing
    def export(self) -> str:
        self._bond_order = {}
        L = []
        L.append("model 100 100")
        L.append(" " + _desc(main=True))
        L.append(" type Mainmodel")
        L.append(" end;")
        L += self._impl(self.project.main, "", {}, 1, is_main=True)
        sidops_text = NL.join(L) + NL
        return self._xml(sidops_text)

    def _term_fixed(self, dg, end, iface, is_main):
        """Fixed direction of an iconic terminal (None: the part takes any direction)."""
        cid, port = end
        c = dg.components[cid]
        if cid in iface:
            return "out"           # a submodel terminal is declared 'in': power enters through the plug
        if c.is_submodel:
            return "in"
        if c.type == "Sidops":
            for d in sidops.parse_port_decls(c.params.get("ports", "")):
                if d["kind"] == "term" and port in (d["name"], d["name"] + "_high", d["name"] + "_low"):
                    return d["dir"]
        return None

    def _term_domain(self, dg, end):
        c = dg.components[end[0]]
        if c.type in lib.INTERFACE_TYPES:
            return c.type[:-4].lower()
        pd = mdl.port_def(c, end[1])
        return getattr(pd, "domain", None) or "electric"

    def _nets(self, dg, iface, is_main, ref, used, ind):
        """Iconic connections: set the port directions; return (connection lines, node elements)."""
        parent = {}

        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for cn in dg.connections:
            if mdl.connection_kind(dg, cn) != "term":
                continue
            if is_main and (cn.src[0] in iface or cn.dst[0] in iface):
                continue
            parent[find(cn.src)] = find(cn.dst)
        groups: dict = {}
        for end in list(parent):
            groups.setdefault(find(end), []).append(end)
        conns, nodes = [], []
        for ends in groups.values():
            ends = sorted(ends, key=lambda e: (dg.components[e[0]].pos[0], dg.components[e[0]].pos[1], e[1]))
            fixed = {e: self._term_fixed(dg, e, iface, is_main) for e in ends}
            if len(ends) == 2:
                a, b = ends
                fa, fb = fixed[a], fixed[b]
                if fa is None and fb is None:
                    fa, fb = "out", "in"
                elif fa is None:
                    fa = "out" if fb == "in" else "in"
                elif fb is None:
                    fb = "out" if fa == "in" else "in"
                if fa != fb:
                    self.port_dir[a], self.port_dir[b] = fa, fb
                    src, dst = (a, b) if fa == "out" else (b, a)
                    conns.append(f"{ref(src)} => {ref(dst)};")
                    continue
            # a node joining three or more terminals (or two with the same fixed direction)
            k = 1
            while f"Node{k}" in used:
                k += 1
            nname = f"Node{k}"
            used.add(nname)
            dom = self._term_domain(dg, ends[0])
            xs = [dg.components[e[0]].pos for e in ends]
            x = sum(q[0] for q in xs) / len(xs)
            y = sum(q[1] for q in xs) / len(xs)
            nodes += self._node(nname, dom, x, y, ind)
            for e in ends:
                d = fixed[e] or "in"
                self.port_dir[e] = d
                conns.append(f"{nname}\\p => {ref(e)};" if d == "in" else f"{ref(e)} => {nname}\\p;")
        return conns, nodes

    def _node(self, name, dom, x, y, ind):
        s = " " * ind
        a, t = DOM[dom]
        self.report.count("nodes")
        return [f"{s}{name} {_num(x)} {_num(y)}", f"{s} " + _desc(), f"{s} knot Node", f"{s}  ports",
                f"{s}   {dom} knot duplicatable none p [1];", f"{s} end;", f"{s} icon bg ellipse",
                f"{s}  figures",
                f"{s}   ellipse {_num(x - 2.4)} {_num(y - 2.4)} {_num(x + 2.4)} {_num(y + 2.4)} color 0 fill 0;",
                f"{s} end;", f"{s} implementation eq", "equations", f"\tequal (collect (p.{a}));",
                f"\tsum (direct (p.{t})) = 0;", "implementation_end;"]

    def _impl(self, dg: mdl.Diagram, prefix: str, own_ports: dict, ind: int, is_main=False) -> list:
        sp_ = " " * ind
        self._orient(dg, own_ports)
        L = [f"{sp_}implementation bg", f"{sp_} submodels"]
        names = {}
        used = set()
        for c in dg.components.values():
            n = _ident(c.name)
            while n in used:
                n += "_"
            used.add(n)
            names[c.id] = n
        iface = {c.id: c for c in dg.components.values() if c.type in lib.INTERFACE_TYPES}

        def ref(end):
            cid, port = end
            return names[cid] if cid in iface else f"{names[cid]}\\{port}"

        conns, nodes = self._nets(dg, iface, is_main, ref, used, ind + 2)
        for c in dg.components.values():
            if c.id in iface:
                if is_main:
                    self.warn(f"{prefix}{c.name}: interface port on the top level is left out")
                    continue
                L.append(f"{sp_}  plug {names[c.id]} {_num(c.pos[0])} {_num(c.pos[1])};")
                continue
            L += self._element(c, dg, prefix + c.name, names[c.id], ind + 2)
        # connections
        splitters = []
        sig_fan: dict = {}
        for cn in dg.connections:
            kind = mdl.connection_kind(dg, cn)
            if kind == "signal":
                sig_fan.setdefault(cn.src, []).append(cn.dst)
        n_split = 0
        for cn in dg.connections:
            if any(e[0] in iface for e in (cn.src, cn.dst)) and is_main:
                continue
            if mdl.connection_kind(dg, cn) == "bond":
                a, b = self._bond_order[cn.id]
                conns.append(f"{ref(a)} => {ref(b)};")
        for src, dsts in sig_fan.items():
            if is_main and (src[0] in iface or any(d[0] in iface for d in dsts)):
                dsts = [d for d in dsts if d[0] not in iface]
                if src[0] in iface or not dsts:
                    continue
            if len(dsts) == 1:
                conns.append(f"{ref(src)} -> {ref(dsts[0])};")
                continue
            n_split += 1
            sname = f"Splitter{n_split}"
            while sname in used:
                n_split += 1
                sname = f"Splitter{n_split}"
            used.add(sname)
            sc = dg.components.get(src[0])
            x, y = (sc.pos[0] + 40, sc.pos[1]) if sc is not None else (0, 0)
            splitters.append((sname, x, y))
            conns.append(f"{ref(src)} -> {sname}\\input;")
            for d in dsts:
                conns.append(f"{sname}\\output -> {ref(d)};")
        for sname, x, y in splitters:
            L += self._splitter(sname, x, y, ind + 2)
        L += nodes
        L.append(f"{sp_} end;")
        L.append(f"{sp_} connections")
        L += [f"{sp_}  {c}" for c in conns]
        L.append(f"{sp_} end;")
        L.append(f"{sp_}implementation_end;")
        return L

    def _splitter(self, name, x, y, ind):
        s = " " * ind
        self.report.count("splitters")
        return [f"{s}{name} {_num(x)} {_num(y)}", f"{s} knot Splitter", f"{s}  ports",
                f"{s}   signal knot duplicatable out output [1];", f"{s}   signal knot in input [1];",
                f"{s} end;", f"{s} icon bg ellipse", f"{s}  figures",
                f"{s}   ellipse {_num(x - 3.2)} {_num(y - 3.2)} {_num(x + 3.2)} {_num(y + 3.2)} color -1 fill 0;",
                f"{s} end;", f"{s} implementation eq", "equations", "\tcollect (output) = input;",
                "implementation_end;"]

    def _element(self, c: mdl.Component, dg, path, name, ind) -> list:
        s = " " * ind
        x, y = _num(c.pos[0]), _num(c.pos[1])
        if c.is_submodel:
            return self._submodel(c, dg, path, name, ind)
        if c.type == "Sidops":
            self.report.count("equation models")
            return [f"{s}{name} {x} {y}", f"{s} " + _desc()] + self._sidops_body(c, path, ind)
        fn = GEN.get(c.type)
        if fn is None:
            self.warn(f"{path}: part type '{c.type}' cannot be exported; left out")
            return []
        inst = _Inst(self, c, dg, path, self._values)
        inst.e = Elem(c.type, label=_LABELS.get(c.type, c.type))
        if lib.get(c.type).category.startswith("Bond"):
            inst.e.label = c.type
        try:
            fn(inst)
        except ExportError as err:
            self.warn(str(err))
            return []
        self.report.count("parts")
        return [f"{s}{name} {x} {y}", f"{s} " + _desc()] + self._body(inst.e, c, ind)

    def _icon(self, e: Elem, c, ind) -> list:
        s = " " * ind
        x, y = float(c.pos[0]), float(c.pos[1])
        lab = e.label.replace("'", "")
        if e.knot or e.shape == "round":
            return [f"{s} icon bg ellipse", f"{s}  figures",
                    f"{s}   text '{lab}' {_num(x)} {_num(y)} color 0 18 bold;", f"{s} end;"]
        if e.shape == "block" or not lib.get(c.type).category.startswith("Bond"):
            return [f"{s} icon bg bottom", f"{s}  figures",
                    f"{s}   rectangle {_num(x - 16)} {_num(y - 16)} {_num(x + 16)} {_num(y + 16)} "
                    f"color 0 fill 15132390;",
                    f"{s}   text '{lab}' {_num(x)} {_num(y)} color 16711680 12 bold;", f"{s} end;"]
        return [f"{s} icon bg bottom", f"{s}  figures",
                f"{s}   text '{lab}' {_num(x)} {_num(y)} color 0 18 bold;", f"{s} end;"]

    def _body(self, e: Elem, c, ind) -> list:
        s = " " * ind
        L = [f"{s} {'knot' if e.knot else 'type'} {e.type_name}"]
        if e.ports:
            L.append(f"{s}  ports")
            L += [f"{s}   {p};" for p in e.ports]
        if e.restrictions:
            L.append(f"{s}  restrictions")
            L += [f"{s}   {r};" for r in e.restrictions]
        L.append(f"{s} end;")
        L += self._icon(e, c, ind)
        L.append(f"{s} implementation eq")
        code = []
        gl = self._global_decls(e.globals_)
        if e.params or gl:
            code.append("parameters")
            code += ["\t" + g for g in gl]
            for n, v, u in e.params:
                code.append(f"\treal {n} = {v}" + (f" {{{u}}}" if u else "") + ";")
        if e.variables:
            code.append("variables")
            code += [f"\treal {v};" for v in dict.fromkeys(e.variables)]
        code.append("equations")
        code += ["\t" + q for q in e.equations]
        L += code
        L.append("implementation_end;")
        return L

    def _sidops_body(self, c, path, ind) -> list:
        s = " " * ind
        code = str(c.params.get("code", ""))
        # parameter values changed in Bondsim (stored on the component) go into the code
        for k, v in c.params.items():
            if k in ("code", "type", "ports"):
                continue
            val = self._values.get(f"{path}.{k}")
            txt = _num(val) if val is not None else str(v)
            new = mdl.set_code_parameter(code, k, txt)
            if new is None:
                self.warn(f"{path}.{k}: could not write the changed value into the equations")
            else:
                code = new
        decls = [d.strip() for d in str(c.params.get("ports", "")).split(";") if d.strip()]
        L = [f"{s} type {_quote_type(c.params.get('type') or 'Equation')}"]
        if decls:
            L.append(f"{s}  ports")
            L += [f"{s}   {d};" for d in decls]
        L.append(f"{s} end;")
        L.append(f"{s} implementation eq")
        L += code.rstrip().replace("\r", "").split("\n")
        L.append("implementation_end;")
        return L

    def _submodel(self, c: mdl.Component, dg, path, name, ind) -> list:
        s = " " * ind
        self.report.count("submodels")
        x, y = _num(c.pos[0]), _num(c.pos[1])
        L = [f"{s}{name} {x} {y}"]
        impls = c.implementations or {}
        # directions of this submodel's bond ports, from the bonds outside
        own = {}
        for p in mdl.port_defs(c):
            if p.kind == "bond":
                d = self.port_dir.get((c.id, p.name))
                if d is None:
                    d = self._inner_pref(c).get(p.name, "in")
                own[p.name] = d
        multi = len(impls) > 1
        if multi:
            L.append(f"{s} specifications active '{c.active}'")
        for iname, idg in impls.items():
            body = []
            si = s + ("  " if multi else "")
            body.append(f"{si} " + _desc())
            body.append(f"{si} type Submodel")
            decls = self._iface_decls(idg, own)
            if decls:
                body.append(f"{si}  ports")
                body += [f"{si}   {d};" for d in decls]
            body.append(f"{si} end;")
            body += self._impl(idg, path + ".", own, len(si) + 1)
            if multi:
                L.append(f"{s}  specification '{iname}'")
                L += body
                L.append(f"{s}  specification_end;")
            else:
                L += body
        if multi:
            L.append(f"{s} end;")
        return L

    def _iface_decls(self, idg, own) -> list:
        out = []
        for ic in sorted(idg.components.values(), key=lambda q: (q.pos[1], q.pos[0])):
            n = _ident(ic.name)
            if ic.type == "SignalInPort":
                out.append(f"signal in {n}")
            elif ic.type == "SignalOutPort":
                out.append(f"signal out {n}")
            elif ic.type == "BondPort":
                out.append(f"power {own.get(ic.name, 'in')} {n}")
            elif ic.type in ("ElectricPort", "RotationPort", "TranslationPort"):
                out.append(f"{ic.type[:-4].lower()} psi in {n}")
        return out

    # -- experiment
    def _xml(self, sidops_text: str) -> str:
        st = mdl.settings_of(self.project)
        method = str(st.get("method", "rk45")).lower()
        step = float(st.get("step", 0) or 0) or 1e-3
        sel = {"euler": 0, "rk4": 4, "rk23": 6, "rk45": 6, "bdf": 8, "radau": 8, "lsoda": 8}.get(method, 8)
        t0, t1 = float(st.get("t_start", 0.0)), float(st.get("t_end", 10.0))
        npts = int(st.get("output_points", 0) or 0)
        out_each = (t1 - t0) / (npts - 1) if npts > 1 else 0.01
        x = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            "<Document>",
            ' <Model version="5.1" build="5.1.7.14274">',
            "  <Sidops><![CDATA[" + sidops_text.replace("]]>", "]] >") + "]]></Sidops>",
            " </Model>",
            " <Experiments>",
            "  <DefaultExperiment><![CDATA[Experiment 1]]></DefaultExperiment>",
            "  <Experiment>",
            "   <Name>Experiment 1</Name>",
            "   <CreatedBy></CreatedBy>",
            f"   <Info>Exported from Bondsim {__version__}</Info>",
            "   <ExpData>",
            "    <VersionNumber>5.1</VersionNumber>",
            "    <RunSpecs>",
            "     <SimulatorSettings>",
            f"      <StartTime>{t0!r}</StartTime>",
            f"      <FinishTime>{t1!r}</FinishTime>",
            "      <AllowPassFinishTime>false</AllowPassFinishTime>",
            "      <Warp>false</Warp>",
            "      <SimulationMode>0</SimulationMode>",
            "      <UseOutputAfterEach>true</UseOutputAfterEach>",
            f"      <OutputAfterEach>{out_each!r}</OutputAfterEach>",
            "      <EventEpsilon>1.0e-6</EventEpsilon>",
            "      <AlgebraicTolerance>1.0e-7</AlgebraicTolerance>",
            "     </SimulatorSettings>",
            "     <IntegrationMethods>",
            f"      <IntegrationMethod><Name>Euler</Name><StepSize>{step!r}</StepSize>"
            "<AutoStepSize>false</AutoStepSize></IntegrationMethod>",
            "      <IntegrationMethod><Name>BackwardEuler</Name><StepSize>0.01</StepSize></IntegrationMethod>",
            "      <IntegrationMethod><Name>AdamsBashforth</Name><StepSize>0.01</StepSize>"
            "<AutoStepSize>false</AutoStepSize></IntegrationMethod>",
            "      <IntegrationMethod><Name>RungeKutta2</Name><StepSize>0.01</StepSize>"
            "<AutoStepSize>false</AutoStepSize></IntegrationMethod>",
            f"      <IntegrationMethod><Name>RungeKutta4</Name><StepSize>{step!r}</StepSize>"
            "<AutoStepSize>false</AutoStepSize></IntegrationMethod>",
            "      <IntegrationMethod><Name>RungeKutta8</Name></IntegrationMethod>",
            "      <IntegrationMethod><Name>RungeKuttaFehlberg</Name><AbsoluteTolerance>1.0e-6</AbsoluteTolerance>"
            "<RelativeTolerance>1.0e-6</RelativeTolerance></IntegrationMethod>",
            "      <IntegrationMethod><Name>VodeAdams</Name></IntegrationMethod>",
            "      <IntegrationMethod><Name>BDFMethod</Name><AbsoluteTolerance>1.0e-5</AbsoluteTolerance>"
            "<RelativeTolerance>1.0e-5</RelativeTolerance></IntegrationMethod>",
            "      <IntegrationMethod><Name>MeBDFiMethod</Name></IntegrationMethod>",
            f"      <SelectedIntegrationMethod>{sel}</SelectedIntegrationMethod>",
            "     </IntegrationMethods>",
            "    </RunSpecs>",
            "   </ExpData>",
            "  </Experiment>",
            " </Experiments>",
            "</Document>",
        ]
        return NL.join(x) + NL


def _quote_type(t: str) -> str:
    t = str(t).strip().strip("'")
    return t if re.fullmatch(r"[A-Za-z_]\w*", t) else f"'{t}'"


def export_emx(project: mdl.Project, path: str | None = None) -> tuple[str, ExportReport]:
    """Return (file text, report); also writes the file when ``path`` is given."""
    exp = Exporter(project)
    text = exp.export()
    if path:
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
    return text, exp.report
