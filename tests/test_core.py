import numpy as np
import pytest

from helpers import build
from bondsim.core.compiler import compile_project, CompileError
from bondsim.core.simulator import simulate
from bondsim.core import linear as L


def bg_motor(R=2.0, Lv=0.16, k=0.6, J=0.1, b=0.1):
    return build({
        "Se": ("Se", {"effort": 24}), "J1": ("One", {}), "R": ("R", {"r": R}), "L": ("I", {"i": Lv}),
        "GY": ("GY", {"r": k}), "J2": ("One", {}), "Jw": ("I", {"i": J}), "bw": ("R", {"r": b}),
        "w": ("Df", {}), "J3": ("One", {}),
    }, [("Se.p", "J1.p"), ("J1.p", "R.p"), ("J1.p", "L.p"), ("J1.p", "GY.p1"), ("GY.p2", "J2.p"),
        ("J2.p", "Jw.p"), ("J2.p", "bw.p"), ("J2.p", "w.p")])


def test_bondgraph_motor_tf():
    cm = compile_project(bg_motor())
    assert set(cm.state_names) == {"L.p", "Jw.p"}
    lm = L.linearize(cm, ["Se.effort"], ["w.flow"])
    num, den = L.tf_coeffs(lm.tf())
    # omega/V = k / (L J s^2 + (R J + L b) s + R b + k^2)
    R, Lv, k, J, b = 2, 0.16, 0.6, 0.1, 0.1
    exp_den = np.array([Lv * J, R * J + Lv * b, R * b + k * k])
    np.testing.assert_allclose(den / den[0], exp_den / exp_den[0], rtol=1e-6)
    np.testing.assert_allclose(num[-1] / den[0], k / exp_den[0], rtol=1e-6)
    r = simulate(cm, {"t_end": 6})
    assert abs(r["w.flow"][-1] - k * 24 / (k * k + R * b)) < 1e-3


def test_dependent_inertias_iconic():
    # motor inertia + gearbox + wheel inertia + wheel -> cart mass: only one independent state
    n, r, Jm, Jw, m = 20.0, 0.05, 1e-4, 2e-3, 1.5
    p = build({"T": ("TorqueSource", {"T": 0.1}), "Jm": ("Inertia", {"J": Jm}), "G": ("Gearbox", {"n": n}),
               "Jw": ("Inertia", {"J": Jw}), "W": ("Wheel", {"r": r}), "M": ("Mass", {"m": m}),
               "S": ("VelocitySensor", {})},
              [("T.a", "Jm.a"), ("Jm.b", "G.a"), ("G.b", "Jw.a"), ("Jw.b", "W.a"), ("W.b", "M.a"), ("M.a", "S.a")])
    cm = compile_project(p)
    assert len(cm.state_names) == 1 and len(cm.demoted) == 2
    r_ = simulate(cm, {"t_end": 1.0})
    # equivalent mass at the cart: m + Jw/r^2 + Jm n^2/r^2; force = T n / r
    meq = m + Jw / r**2 + Jm * n**2 / r**2
    a = 0.1 * n / r / meq
    assert abs(r_["S.v"][-1] - a * 1.0) < 1e-6


def test_feedforward_differentiator():
    p = build({"s": ("Sine", {"amplitude": 1, "frequency": 1}), "d": ("Differentiator", {}),
               "i": ("Integrator", {})}, [("s.output", "d.input"), ("d.output", "i.input")])
    cm = compile_project(p)
    r = simulate(cm, {"t_end": 2})
    np.testing.assert_allclose(r["i.output"], r["s.output"], atol=1e-6)
    np.testing.assert_allclose(r["d.output"], 2 * np.pi * np.cos(2 * np.pi * r.t), atol=1e-6)


def test_discrete_loop_matches_continuous_at_high_rate():
    # P control of 1/(s(s+1)) with sampled controller
    def model(discrete):
        spec = {"ref": ("Step", {}), "e": ("Sum", {"signs": "+-"}), "K": ("Gain", {"K": 2}),
                "P": ("TransferFunction", {"numerator": "[1]", "denominator": "[1 1 0]"})}
        conns = [("ref.output", "e.input1"), ("P.output", "e.input2"), ("e.output", "K.input")]
        if discrete:
            spec.update({"S": ("Sample", {}), "H": ("Hold", {})})
            conns += [("K.output", "S.input"), ("S.output", "H.input"), ("H.output", "P.input")]
        else:
            conns += [("K.output", "P.input")]
        return build(spec, conns)
    rc = simulate(compile_project(model(False)), {"t_end": 5, "method": "rk4", "step": 1e-3})
    rd = simulate(compile_project(model(True)), {"t_end": 5, "method": "rk4", "step": 5e-4,
                                                  "discrete_ts": 1e-3})
    assert np.max(np.abs(rc["P.output"] - rd["P.output"])) < 5e-3
    # very slow sampling makes it oscillate more
    rs = simulate(compile_project(model(True)), {"t_end": 5, "method": "rk4", "step": 1e-3,
                                                  "discrete_ts": 0.5})
    assert rs["P.output"].max() > rc["P.output"].max() + 0.05


def test_discrete_tf_euler():
    # integrator 1/s discretised with forward Euler: T/(z-1)
    p = build({"c": ("Constant", {"value": 1}), "D": ("DiscreteTransferFunction",
               {"numerator": "[0.1]", "denominator": "[1 -1]", "sample_time": "0.1"})},
              [("c.output", "D.input")])
    r = simulate(compile_project(p), {"t_end": 1.0, "output_points": 11, "method": "rk4"})
    np.testing.assert_allclose(r["D.y"], 0.1 * np.arange(11), atol=1e-9)


def test_cart_pendulum_energy_conserved():
    # cart (mass M) with pendulum (point mass m at length l), bond graph with MTFs
    g, M, m, l = 9.81, 1.0, 0.2, 0.5
    # coordinates: cart velocity xd (1-junction), pendulum angle rate wd (1-junction)
    # mass velocities: vx = xd + l cos(th) wd ; vy = -l sin(th) wd
    p = build({
        "Jx": ("One", {}), "Mc": ("I", {"i": M}),
        "Jw": ("One", {}), "th": ("Dq", {"q_initial": 0.3}), "Jr": ("I", {"i": 0.01}),
        "Jvx": ("One", {}), "mx": ("I", {"i": m}), "Zx": ("Zero", {}),
        "Jvy": ("One", {}), "my": ("I", {"i": m}), "gy": ("Se", {"effort": -m * g}),
        "Tx": ("MTF", {}), "Ty": ("MTF", {}),
        "cx": ("Expression", {"expression": f"{l}*cos(input1)"}),
        "sy": ("Expression", {"expression": f"-{l}*sin(input1)"}),
    }, [
        ("Jx.p", "Mc.p"), ("Jw.p", "th.p"), ("Jw.p", "Jr.p"),
        # vx = xd + l cos wd  -> 0-junction summing flows
        ("Jx.p", "Zx.p"), ("Jw.p", "Tx.p1"), ("Tx.p2", "Zx.p"), ("Zx.p", "Jvx.p"), ("Jvx.p", "mx.p"),
        ("Jw.p", "Ty.p1"), ("Ty.p2", "Jvy.p"), ("Jvy.p", "my.p"), ("gy.p", "Jvy.p"),
        ("th.q", "cx.input1"), ("th.q", "sy.input1"), ("cx.output", "Tx.r"), ("sy.output", "Ty.r"),
    ])
    cm = compile_project(p)
    r = simulate(cm, {"t_end": 3, "rtol": 1e-9, "atol": 1e-11, "max_step": 0.005})
    th = r["th.q"]
    vx, vy = r["f:mx"], r["f:my"]
    xd = r["f:Mc"]
    E = 0.5 * M * xd**2 + 0.5 * m * (vx**2 + vy**2) + m * g * l * np.cos(th) + 0.5 * 0.01 * r["f:Jr"]**2
    assert sorted(s.sym.name for s in cm.demoted) == ["mx.p", "my.p"]
    assert np.ptp(E) < 1e-5 * abs(E[0]) + 1e-8
    # horizontal momentum is conserved
    px = M * xd + m * vx
    assert np.ptp(px) < 1e-6


def test_missing_ground_reports():
    p = build({"V": ("VoltageSource", {}), "R": ("Resistor", {})}, [("V.p", "R.p"), ("V.n", "R.n")])
    with pytest.raises(CompileError) as e:
        compile_project(p)
    assert "Ground" in str(e.value)


def test_submodel_and_implementations():
    from bondsim.core import model as m
    p = build({"s": ("Step", {}), "g": ("Gain", {"K": 3})}, [("s.output", "g.input")])
    sub = m.implode(p.main, [p.main.by_name("g").id], "Ctrl")
    m.add_implementation(sub, "double")
    impl = sub.implementations["double"]
    for c in impl.components.values():
        if c.type == "Gain":
            c.params["K"] = "6"
    r1 = simulate(compile_project(p), {"t_end": 1})
    sub.active = "double"
    r2 = simulate(compile_project(p), {"t_end": 1})
    assert abs(r1["Ctrl.g.output"][-1] - 3) < 1e-12 and abs(r2["Ctrl.g.output"][-1] - 6) < 1e-12


def test_submodel_parameters_and_globals():
    from bondsim.core import model as m
    p = build({"s": ("Step", {}), "g": ("Gain", {"K": "2*gain"})}, [("s.output", "g.input")],
              globals_=[{"name": "base", "value": "5"}])
    sub = m.implode(p.main, [p.main.by_name("g").id], "Ctrl")
    sub.params["gain"] = "base + 1"
    r = simulate(compile_project(p), {"t_end": 1})
    assert abs(r["Ctrl.g.output"][-1] - 12) < 1e-12
    r2 = simulate(compile_project(p, overrides={"base": 0}), {"t_end": 1})
    assert abs(r2["Ctrl.g.output"][-1] - 2) < 1e-12


def test_equation_block():
    code = """parameters
        tau = 0.5;
    initialvalues
        x = 0;
    equations
        ddt(x) = (input - x)/tau;
        output = x;"""
    p = build({"s": ("Step", {}), "E": ("EquationBlock", {"code": code})}, [("s.output", "E.input")])
    r = simulate(compile_project(p), {"t_end": 2})
    assert abs(r["E.output"][-1] - (1 - np.exp(-4))) < 1e-5


def test_state_space_observer_block():
    A = np.array([[0, 1], [-2, -3]]); B = np.array([[0], [1]]); C = np.array([[1, 0]])
    Lg = L.observer_gain(A, C, [-10, -11])
    Ao, Bo, Co, Do = L.observer_ss(A, B, C, Lg)
    mt = L.matrix_text
    p = build({"u": ("Step", {}), "P": ("StateSpace", {"A": "[0 1; -2 -3]", "B": "[0; 1]", "C": "[1 0]",
                                                        "D": "[0]", "x_initial": "[0.5; 0]"}),
               "O": ("StateSpace", {"A": mt(Ao, 12), "B": mt(Bo, 12), "C": mt(Co, 12), "D": mt(Do, 12)})},
              [("u.output", "P.input"), ("u.output", "O.input1"), ("P.output", "O.input2")])
    r = simulate(compile_project(p), {"t_end": 3})
    assert abs(r["O.output1"][-1] - r["P.output"][-1]) < 1e-4
