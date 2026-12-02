"""Regenerate the example models:  .venv/bin/python examples/make_examples.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bondsim.core import model as m  # noqa: E402
from bondsim.core.compiler import compile_project  # noqa: E402
from bondsim.core.simulator import simulate  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def make(spec, conns, settings=None, globals_=None, plots=None, desc=""):
    p = m.Project()
    ids = {}
    for name, (typ, pos, params) in spec.items():
        c = m.new_component(p.main, typ, pos, name)
        c.params.update({k: str(v) for k, v in (params or {}).items()})
        ids[name] = c.id
    for a, b in conns:
        an, ap = a.split(".", 1)
        bn, bp = b.split(".", 1)
        m.connect(p.main, (ids[an], ap), (ids[bn], bp))
    p.settings = settings or {}
    p.globals = globals_ or []
    p.plots = plots or []
    p.description = desc
    return p


def save(p, name, check):
    path = os.path.join(HERE, name)
    p.save(path)
    r = simulate(compile_project(p))
    for var in check:
        assert var in r, var
    print("ok", name)


# 1 RC circuit (iconic diagram)
p = make({
    "V": ("VoltageSource", (100, 200), {"V": 5}),
    "R": ("Resistor", (220, 120), {"R": 1000}),
    "C": ("Capacitor", (340, 200), {"C": 100e-6}),
    "G": ("Ground", (220, 300), {}),
    "Vc": ("VoltageSensor", (460, 200), {}),
}, [("V.p", "R.p"), ("R.n", "C.p"), ("C.n", "G.p"), ("V.n", "G.p"), ("C.p", "Vc.p"), ("Vc.n", "G.p")],
    {"t_end": 0.5}, plots=[{"title": "Capacitor voltage", "x": "time", "ys": ["Vc.u", "C.i"]}],
    desc="RC circuit built from iconic (ideal physical model) components.")
save(p, "01 RC circuit (iconic diagram).bsim", ["Vc.u"])

# 2 mass-spring-damper as a bond graph
p = make({
    "F": ("MSe", (100, 200), {}),
    "step": ("Step", (100, 80), {"amplitude": 10, "start_time": 0.5}),
    "J1": ("One", (240, 200), {}),
    "m": ("I", (240, 80), {"i": 2}),
    "k": ("C", (360, 200), {"c": 1 / 50}),
    "b": ("R", (240, 320), {"r": 3}),
    "v": ("Df", (360, 320), {}),
    "x": ("Integrator", (480, 320), {}),
}, [("step.output", "F.effort"), ("F.p", "J1.p"), ("J1.p", "m.p"), ("J1.p", "k.p"), ("J1.p", "b.p"),
    ("J1.p", "v.p"), ("v.flow", "x.input")],
    {"t_end": 5}, plots=[{"title": "Mass", "x": "time", "ys": ["x.output", "v.flow"]}],
    desc="Mass-spring-damper as a bond graph: Se -> 1-junction with I (mass), C (spring), R (damper).")
save(p, "02 Mass-spring-damper (bond graph).bsim", ["x.output"])

# 3 feedback loop with PID and actuator limit (block diagram)
p = make({
    "ref": ("Step", (80, 200), {"amplitude": 1}),
    "e": ("Sum", (200, 200), {"signs": "+-"}),
    "pid": ("PID", (320, 200), {"Kp": 20, "Ki": 5, "Kd": 2, "tau_d": 0.01}),
    "lim": ("Limiter", (440, 200), {"minimum": -12, "maximum": 12}),
    "plant": ("TransferFunction", (560, 200), {"numerator": "[1]", "denominator": "[0.5 1 0]"}),
}, [("ref.output", "e.input1"), ("e.output", "pid.error"), ("pid.output", "lim.input"),
    ("lim.output", "plant.input"), ("plant.output", "e.input2")],
    {"t_end": 5}, plots=[{"title": "Response", "x": "time", "ys": ["ref.output", "plant.output"]},
                         {"title": "Control effort", "x": "time", "ys": ["lim.output", "pid.output"]}],
    desc="Unity feedback loop with a PID controller and an actuator limiter.")
save(p, "03 Feedback loop with PID (block diagram).bsim", ["plant.output"])

# 4 sampled controller (A/D, discrete controller, D/A)
p = make({
    "ref": ("Step", (80, 200), {"amplitude": 1}),
    "e": ("Sum", (200, 200), {"signs": "+-"}),
    "AD": ("Sample", (320, 200), {}),
    "ctrl": ("DiscreteTransferFunction", (440, 200), {"numerator": "[4 -3.6]", "denominator": "[1 -0.6]"}),
    "DA": ("Hold", (560, 200), {}),
    "plant": ("TransferFunction", (680, 200), {"numerator": "[1]", "denominator": "[1 1 0]"}),
}, [("ref.output", "e.input1"), ("e.output", "AD.input"), ("AD.output", "ctrl.input"),
    ("ctrl.output", "DA.input"), ("DA.output", "plant.input"), ("plant.output", "e.input2")],
    {"t_end": 5, "method": "rk4", "step": 0.001, "discrete_ts": 0.05},
    plots=[{"title": "Sampled control loop", "x": "time", "ys": ["plant.output", "DA.output"]}],
    desc="Discrete controller between a sampler (A/D) and a hold (D/A). Change the discrete "
         "sample time in Run Properties to see the effect of slower sampling.")
save(p, "04 Discrete controller (sample and hold).bsim", ["plant.output"])

# 5 pendulum with fixed pivot (bond graph, nonlinear)
p = make({
    "J": ("I", (240, 80), {"i": "m*l^2"}),
    "one": ("One", (240, 200), {}),
    "b": ("R", (120, 200), {"r": 0.01}),
    "grav": ("MSe", (360, 200), {}),
    "th": ("Dq", (240, 320), {"q_initial": 2.5}),
    "torque": ("Expression", (480, 320), {"expression": "-m*g*l*sin(input1)"}),
}, [("one.p", "J.p"), ("one.p", "b.p"), ("grav.p", "one.p"), ("one.p", "th.p"),
    ("th.q", "torque.input1"), ("torque.output", "grav.effort")],
    {"t_end": 10, "rtol": 1e-8},
    globals_=[{"name": "m", "value": "0.2", "unit": "kg", "desc": "pendulum mass"},
              {"name": "l", "value": "0.5", "unit": "m", "desc": "length"},
              {"name": "g", "value": "9.81", "unit": "m/s2", "desc": "gravity"}],
    plots=[{"title": "Angle", "x": "time", "ys": ["th.q"]}, {"title": "Phase plane", "x": "th.q", "ys": ["f:J"]}],
    desc="Nonlinear pendulum: gravity torque from a modulated effort source, angle from a Dq sensor. "
         "Uses global parameters m, l, g.")
save(p, "05 Pendulum (nonlinear bond graph).bsim", ["th.q"])
