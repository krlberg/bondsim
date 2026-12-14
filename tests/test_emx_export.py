"""20-sim export: export -> import again -> simulate, and compare with the original model."""
import glob
import os
import re

import numpy as np
import pytest

from bondsim.core import model as mdl
from bondsim.core.compiler import compile_project
from bondsim.core.emx import import_emx
from bondsim.core.emx_export import export_emx
from bondsim.core.simulator import simulate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = sorted(glob.glob(os.path.join(ROOT, "examples", "*.bsim")))
SETTINGS = {"t_end": 2.0, "method": "rk4", "step": 1e-3, "output_points": 201}   # fixed step: same steps for both


def _states(p, t_end=2.0):
    s = dict(SETTINGS, t_end=t_end)
    r = simulate(compile_project(p), s)
    half = len(r.t) // 2
    return (sorted(float(r.data[n][half]) for n in r.state_names),
            sorted(float(r.data[n][-1]) for n in r.state_names))


def round_trip(p, tmp_path, name="model"):
    path = os.path.join(tmp_path, name + ".emx")
    text, rep = export_emx(p, path)
    p2, irep = import_emx(path)
    assert not [w for w in irep.warnings if "skipped" in w or "unsupported" in w], irep.warnings
    return text, rep, p2


def assert_same(p, p2):
    for a, b in zip(_states(p), _states(p2)):
        assert len(a) == len(b)
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8)


class Builder:
    def __init__(self, dg):
        self.dg = dg
        self.c = {}

    def add(self, name, typ, pos=(0, 0), **params):
        c = mdl.new_component(self.dg, typ, pos, name)
        c.params.update({k: str(v) for k, v in params.items()})
        self.c[name] = c
        return c

    def wire(self, *pairs):
        for a, b in pairs:
            an, ap = a.split(".", 1)
            bn, bp = b.split(".", 1)
            mdl.connect(self.dg, (self.c[an].id, ap), (self.c[bn].id, bp))


@pytest.mark.parametrize("path", EXAMPLES, ids=[os.path.basename(p) for p in EXAMPLES])
def test_examples_round_trip(path, tmp_path):
    p = mdl.Project.load(path)
    text, rep, p2 = round_trip(p, tmp_path)
    if "Discrete" in path:
        assert rep.warnings          # discrete blocks are reported as not exported exactly
        compile_project(p2)
        return
    assert rep.warnings == []
    assert_same(p, p2)


def test_motor_round_trip(tmp_path):
    from bondsim.selftest import _motor
    p = _motor()
    _, rep, p2 = round_trip(p, tmp_path)
    assert rep.warnings == []
    assert_same(p, p2)


def iconic_model():
    p = mdl.Project()
    b = Builder(p.main)
    A = b.add
    A("sine", "Sine", (0, 0), amplitude=12, frequency=1, offset=12)
    A("V", "VoltageSource", (0, 100))
    A("R", "Resistor", (100, 100), R=2)
    A("Ammeter", "CurrentSensor", (150, 100))
    A("L", "Inductor", (200, 100), L=0.1, i_initial=0.2)
    A("C", "Capacitor", (300, 150), C=0.01, u_initial=1)
    A("Vm", "VoltageSensor", (320, 150))
    A("M", "DCMotor", (300, 100), k=0.5)
    A("GND", "Ground", (200, 250))
    A("Is", "CurrentSource", (50, 250), I=0.5)
    A("R2", "Resistor", (80, 250), R=10)
    A("J", "Inertia", (400, 100), J=0.01, omega_initial=1)
    A("gear", "Gearbox", (450, 100), n=3)
    A("dR", "RotationalDamper", (500, 50), d=0.02)
    A("wS", "RotVelocitySensor", (500, 80))
    A("phiS", "RotPositionSensor", (500, 110), phi_initial=0.3)
    A("TS", "TorqueSource", (500, 140), T=0.1)
    A("fixR", "FixedRotation", (500, 170))
    A("Tm", "RotEffortSensor", (550, 100))
    A("kR", "RotationalSpring", (600, 100), k=5, x_initial=0.1)
    A("wheel", "Wheel", (650, 100), r=0.05)
    A("m", "Mass", (700, 100), m=2, v_initial=0.1)
    A("k", "Spring", (700, 50), k=100)
    A("xS", "PositionSensor", (700, 30), x_initial=0.01)
    A("vS", "VelocitySensor", (700, 10))
    A("F", "ForceSource", (700, 150), F=1)
    A("Fm", "ForceSensor", (750, 100))
    A("d", "Damper", (800, 100), d=3)
    A("fix", "Fixed", (850, 100))
    A("step", "Step", (0, 400), amplitude=2, start_time=0.5)
    A("Ws", "AngularVelocitySource", (100, 400))
    A("dR2", "RotationalDamper", (200, 400), d=0.5)
    A("fixR2", "FixedRotation", (300, 400))
    A("Vsrc", "VelocitySource", (100, 500), v=0.3)
    A("d3", "Damper", (200, 500), d=1)
    b.wire(("sine.output", "V.V"), ("V.p", "R.p"), ("R.n", "Ammeter.p"), ("Ammeter.n", "L.p"),
           ("L.n", "C.p"), ("L.n", "M.p"), ("L.n", "Vm.p"),
           ("V.n", "GND.p"), ("C.n", "GND.p"), ("M.n", "GND.p"), ("Vm.n", "GND.p"),
           ("Is.n", "GND.p"), ("R2.n", "GND.p"), ("Is.p", "R2.p"),
           ("M.shaft", "J.a"), ("J.b", "gear.a"),
           ("gear.b", "dR.a"), ("gear.b", "wS.a"), ("gear.b", "phiS.a"), ("gear.b", "TS.a"),
           ("gear.b", "Tm.a"), ("TS.ref", "fixR.a"),
           ("Tm.b", "kR.a"), ("kR.b", "wheel.a"),
           ("wheel.b", "m.a"), ("wheel.b", "k.a"), ("wheel.b", "xS.a"), ("wheel.b", "vS.a"),
           ("wheel.b", "F.a"), ("m.b", "Fm.a"), ("Fm.b", "d.a"), ("d.b", "fix.a"),
           ("step.output", "Ws.omega"), ("Ws.a", "dR2.a"), ("dR2.b", "fixR2.a"),
           ("Vsrc.a", "d3.a"))
    return p


def test_iconic_parts_round_trip(tmp_path):
    p = iconic_model()
    text, rep, p2 = round_trip(p, tmp_path, "iconic")
    assert rep.warnings == []
    assert rep.counts.get("nodes", 0) >= 3        # the ground, the gear output and the wheel nodes
    assert "knot Node" in text
    assert_same(p, p2)


def signal_model():
    p = mdl.Project()
    p.globals = [{"name": "gain", "value": "1.5", "unit": "", "desc": ""}]
    b = Builder(p.main)
    A = b.add
    A("step", "Step", (0, 0), amplitude=1, start_time=0.2)
    A("ramp", "Ramp", (0, 50), slope=0.5, start_time=0.1)
    A("sine", "Sine", (0, 100), amplitude=1, frequency=2, phase=0.3, offset=0.1)
    A("pulse", "Pulse", (0, 150), amplitude=2, start_time=0.3, stop_time=0.8)
    A("sq", "WaveGenerator", (0, 200), shape="square", amplitude=1, frequency=1.3)
    A("tri", "WaveGenerator", (0, 250), shape="triangle", amplitude=1, frequency=1.3)
    A("saw", "WaveGenerator", (0, 300), shape="sawtooth", amplitude=1, frequency=1.3)
    A("c", "Constant", (0, 350), value="2*gain")
    A("sum", "Sum", (100, 0), signs="+-+")
    A("prod", "Product", (100, 50))
    A("div", "Divide", (100, 100))
    A("expr", "Expression", (100, 150), inputs=2, expression="input1*sin(input2) + gain + t")
    A("lim", "Limiter", (150, 0), minimum=-0.5, maximum=0.5)
    A("dz", "DeadZone", (150, 50), width=0.2)
    A("abs", "Abs", (150, 100))
    A("sw", "Switch", (150, 150), threshold=0.5)
    A("int", "Integrator", (200, 0), initial=0.2)
    A("lpf", "FirstOrderLowPass", (200, 50), tau=0.1, initial=0.1)
    A("tf", "TransferFunction", (200, 100), numerator="[1, 2]", denominator="[1, 3, 2]")
    A("ss", "StateSpace", (200, 150), A="[-1, 0; 1, -2]", B="[1; 0]", C="[0, 1]", D="[0]",
      x_initial="[0.1; 0]")
    A("mg", "MatrixGain", (250, 0), K="[1, 2; 3, 4]")
    A("pid", "PID", (250, 50), Kp=2, Ki=1, Kd=0.1, tau_d=0.05)
    A("diff", "Differentiator", (250, 100))
    A("eq", "EquationBlock", (250, 150), inputs="u", outputs="y",
      code="parameters\n  a = 2;\ninitialvalues\n  x = 0.5;\nequations\n  ddt(x) = -a*x + u;\n  y = x^2;")
    # fix up port names: the Sum has three inputs, the Expression two
    b.wire(("step.output", "sum.input1"), ("ramp.output", "sum.input2"), ("sine.output", "sum.input3"),
           ("sum.output", "lim.input"), ("sine.output", "prod.input1"), ("pulse.output", "prod.input2"),
           ("prod.output", "dz.input"), ("sq.output", "div.numerator"), ("c.output", "div.denominator"),
           ("tri.output", "expr.input1"), ("saw.output", "expr.input2"),
           ("expr.output", "abs.input"), ("tri.output", "sw.input1"), ("sine.output", "sw.control"),
           ("saw.output", "sw.input2"), ("lim.output", "int.input"), ("dz.output", "lpf.input"),
           ("abs.output", "tf.input"), ("sw.output", "ss.input"), ("tf.output", "mg.input1"),
           ("ss.output", "mg.input2"), ("mg.output1", "pid.error"), ("sine.output", "diff.input"),
           ("div.output", "eq.u"))
    # a submodel with two implementations, signal and bond-graph ports
    sub = mdl.new_component(p.main, mdl.SUBMODEL, (400, 100), "plant")
    for impl, k in (("default", "0.8"), ("stiff", "3")):
        dg = sub.implementations.get(impl) or mdl.add_implementation(sub, impl)
        dg.components.clear()
        dg.connections.clear()
        s = Builder(dg)
        s.add("u", "SignalInPort", (0, 0))
        s.add("y", "SignalOutPort", (300, 0))
        s.add("p", "BondPort", (0, 100))
        s.add("mse", "MSe", (100, 0))
        s.add("one", "One", (150, 0))
        s.add("R", "R", (150, 50), r=k)
        s.add("I", "I", (200, 0), i=0.5)
        s.wire(("u.output", "mse.effort"), ("mse.p", "one.p"), ("one.p", "R.p"), ("one.p", "I.p"),
               ("one.p", "p.inner"), ("one.flow", "y.input"))
    sub.active = "stiff"
    b.c["plant"] = sub
    A("Sf", "Sf", (500, 100), flow="0.1*gain")
    b.wire(("pid.output", "plant.u"), ("Sf.p", "plant.p"))
    return p


def test_signal_blocks_and_submodels_round_trip(tmp_path):
    p = signal_model()
    compile_project(p)
    text, rep, p2 = round_trip(p, tmp_path, "signals")
    assert rep.warnings == []
    assert "knot Splitter" in text                         # 'sine' feeds four blocks
    assert "specifications active 'stiff'" in text
    assert re.search(r"real global gain = 1\.5;", text)
    assert_same(p, p2)
    # the other implementation also survives
    sub2 = next(c for c in p2.main.components.values() if c.is_submodel)
    assert sorted(sub2.implementations) == ["default", "stiff"] and sub2.active == "stiff"


def test_file_format(tmp_path):
    from bondsim.selftest import _motor
    p = _motor()
    p.settings = {"t_start": 0.0, "t_end": 5.0}
    text, _ = export_emx(p)
    assert text.startswith('<?xml version="1.0" encoding="UTF-8"?>\r\n<Document>')
    assert "\n" not in text.replace("\r\n", "")              # CRLF line endings throughout
    assert "<FinishTime>5.0</FinishTime>" in text
    import xml.etree.ElementTree as ET
    root = ET.fromstring(text)
    sid = root.find("Model/Sidops").text
    assert sid.startswith("model ") and "type Mainmodel" in sid
    assert "knot OneJunction" in sid and "type GY" in sid
    # every bond goes from an 'out' port to an 'in' port
    decl, cur = {}, None
    for line in sid.splitlines():
        m = re.fullmatch(r"\s+(\w+) [-\d.]+ [-\d.]+", line)
        if m:
            cur = m.group(1)
        m = re.fullmatch(r"\s+power ((?:\w+ )+)(\w+)(?: \[1\])?;", line)
        if m and cur:
            decl[(cur, m.group(2))] = m.group(1).split()
    bonds = re.findall(r"(\w+)\\(\w+) => (\w+)\\(\w+);", sid)
    assert len(bonds) == 8
    for a, pa, b, pb in bonds:
        assert {"out", "none"} & set(decl[(a, pa)]), (a, pa)
        assert {"in", "none"} & set(decl[(b, pb)]), (b, pb)


def test_unknown_values_and_warnings(tmp_path):
    p = mdl.Project()
    b = Builder(p.main)
    b.add("n", "Noise", (0, 0), mean=0.5)
    b.add("g", "Gain", (100, 0), K=2)
    b.wire(("n.output", "g.input"))
    text, rep = export_emx(p)
    assert any("noise" in w for w in rep.warnings)
    assert "output = mean;" in text
