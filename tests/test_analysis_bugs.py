"""Regression tests for bugs found in the analysis / code-export tools."""
import numpy as np
import pytest

from helpers import build
from bondsim.core import linear as L
from bondsim.core.compiler import compile_project


def msd_with_position_integrator():
    # the spring's C already integrates the velocity; the Integrator adds a duplicate,
    # uncontrollable mode at s = 0
    return build({"F": ("MSe", {}), "step": ("Step", {"amplitude": 10}), "J1": ("One", {}),
                  "m": ("I", {"i": 2}), "k": ("C", {"c": 1 / 50}), "b": ("R", {"r": 3}),
                  "v": ("Df", {}), "x": ("Integrator", {})},
                 [("step.output", "F.effort"), ("F.p", "J1.p"), ("J1.p", "m.p"), ("J1.p", "k.p"),
                  ("J1.p", "b.p"), ("J1.p", "v.p"), ("v.flow", "x.input")])


def test_minimal_tf_without_slycot():
    # python-control's ss minreal needs slycot; without it the TF silently stayed non-minimal
    lm = L.linearize(compile_project(msd_with_position_integrator()), ["step.output"], ["x.output", "v.flow"])
    num, den = L.tf_coeffs(lm.tf(0, 0))
    np.testing.assert_allclose(den, [1, 1.5, 25], rtol=1e-9)
    np.testing.assert_allclose(num, [0.5], rtol=1e-9)
    num, den = L.tf_coeffs(lm.tf(1, 0))
    np.testing.assert_allclose(den, [1, 1.5, 25], rtol=1e-9)
    np.testing.assert_allclose(num, [0.5, 0.0], atol=1e-12)
    # the non-minimal TF is still available
    assert len(L.tf_coeffs(lm.tf(0, 0, minimal=False))[1]) == 4


def test_minimal_realization_badly_scaled_motor():
    # small DC motor (tiny inertia/inductance) + position integrator: already minimal
    Lm, R, k, J, b = 2.78e-3, 2.14, 2.56e-2, 1.49e-6, 3.333e-6
    A = np.array([[-R / Lm, -k / J, 0], [k / Lm, -b / J, 0], [0, 1 / J, 0]])
    B = np.array([[1.0], [0], [0]])
    C = np.array([[0, 0, 1.0]])
    Ar, Br, Cr = L.minimal_realization(A, B, C)
    assert Ar.shape == (3, 3)
    lm = L.LinearModel(A, B, C, np.zeros((1, 1)), [], [], [])
    num, den = L.tf_coeffs(lm.tf())
    np.testing.assert_allclose(den, [1, R / Lm + b / J, (R * b + k * k) / (Lm * J), 0], rtol=1e-8)
    np.testing.assert_allclose(num, [k / (Lm * J)], rtol=1e-8)


def test_bode_margins_exact_and_crossover_in_range():
    from bondsim.gui import linplots as LP
    # 1e4 / (s (s+100) (s+1000)): gain crossover at 0.1 rad/s, below the plotted
    # decade range of the poles -> the grid search reported "PM = inf"
    num, den = [1e4], np.polymul([1, 0], np.polymul([1, 100], [1, 1000]))
    m = LP.margins(num, den, LP.freq_range(num, den))
    assert abs(m["wp"] - 0.1) < 1e-4 and abs(m["pm"] - 89.937) < 1e-2
    assert abs(m["gm"] - 20 * np.log10(11000)) < 1e-6 and abs(m["wg"] - np.sqrt(1e5)) < 1e-6
    assert LP.freq_range(num, den)[0] <= 0.01
    # sharp resonance: the phase crossover at w = 1 must not be interpolated
    m = L.loop_margins([1], [1, 0.01, 1, 0])
    assert abs(m["gm"] - (-40.0)) < 1e-6 and abs(m["wg"] - 1.0) < 1e-9
    # negative DC gain: -180 deg at w = 0 is a phase crossover (MATLAB: Gm = 0.5 at w = 0)
    m = L.loop_margins([10], [1, 4, -5])
    assert abs(m["gm"] - 20 * np.log10(0.5)) < 1e-9 and m["wg"] == 0.0
    assert abs(m["pm"] - 40.3547) < 1e-3


def test_observer_with_direct_feedthrough():
    # y = C x + D u: the observer must subtract D u from the measurement
    A = np.array([[0.0, 1.0], [-2.0, -3.0]])
    B = np.array([[0.0], [1.0]])
    C = np.array([[1.0, 0.0]])
    D = np.array([[0.5]])
    Lg = L.observer_gain(A, C, [-8, -9])
    Ao, Bo, Co, Do = L.observer_ss(A, B, C, Lg, D)
    # simulate plant + observer with Euler; estimation error must decay to 0
    x, xh = np.array([1.0, -1.0]), np.zeros(2)
    dt = 1e-4
    for k in range(int(3 / dt)):
        u = np.sin(k * dt * 5) + 1.0
        y = C @ x + D[:, 0] * u
        x = x + dt * (A @ x + B[:, 0] * u)
        xh = xh + dt * (Ao @ xh + Bo @ np.concatenate([[u], y]))
    np.testing.assert_allclose(xh, x, atol=1e-6)


def test_c2d_matched_like_matlab():
    import control as ct
    s = ct.tf("s")
    # reference values: MATLAB R2025a, c2d(H, 0.05, 'matched'), zpkdata gain
    cases = [(37.5 / (s**2 + 13.5 * s + 35), 0.0338403964959152, [-1]),
             (10 / (s * (s + 5)), 0.0110599608464298, [-1]),      # python-control: NaN
             (3 / s**2, 0.00375, [-1]),
             (s / (s + 1)**2, 0.0475713806906311, [1]),
             ((2 * s + 1) / (s + 3), 1.88053904782605, [np.exp(-0.025)]),
             (1 / (s * (s + 1) * (s + 2)), 2.90070868024014e-05, [-1, -1])]
    for H, k, zeros in cases:
        Hd = L.discretize(H, 0.05, "matched")
        num, den = L.tf_coeffs(Hd)
        assert np.all(np.isfinite(num)) and np.all(np.isfinite(den))
        np.testing.assert_allclose(num[0], k, rtol=1e-9)
        np.testing.assert_allclose(np.sort(np.roots(num).real), np.sort(zeros), atol=1e-6)
        np.testing.assert_allclose(np.sort(np.roots(den)), np.sort(np.exp(ct.poles(H) * 0.05)), atol=1e-6)


def test_matlab_script_without_inputs():
    # autonomous model (pendulum): B and D must keep their shape, else MATLAB's
    # ctrb(A, B) fails with "A must be square with as many rows as B"
    lm = L.LinearModel(np.array([[-0.2, 0.78], [20.0, 0.0]]), np.zeros((2, 0)), np.array([[0.0, 1.0]]),
                       np.zeros((1, 0)), ["J.p", "th.q"], [], ["th.q"])
    code = L.matlab_script(lm)
    assert "B = zeros(2, 0);" in code and "D = zeros(1, 0);" in code
    assert "sys.InputName = {};" in code
    lm.states = ["it's", "th.q"]
    assert "sys.StateName = {'it''s', 'th.q'};" in L.matlab_script(lm)


def test_motor_with_friction_minimal_tf():
    # position + velocity sensors give an extra (unobservable from omega) angle state
    p = build({"V": ("VoltageSource", {"V": 24}), "R": ("Resistor", {"R": 2}), "L": ("Inductor", {"L": 0.16}),
               "M": ("DCMotor", {"k": 0.6}), "J": ("Inertia", {"J": 0.1}), "b": ("RotationalDamper", {"d": 0.1}),
               "G": ("Ground", {}), "A": ("RotPositionSensor", {}), "W": ("RotVelocitySensor", {})},
              [("V.p", "R.p"), ("R.n", "L.p"), ("L.n", "M.p"), ("M.n", "G.p"), ("V.n", "G.p"),
               ("M.shaft", "J.a"), ("J.b", "b.a"), ("J.a", "A.a"), ("J.a", "W.a")])
    lm = L.linearize(compile_project(p), ["V.V"], ["W.omega"])
    num, den = L.tf_coeffs(lm.tf())
    np.testing.assert_allclose(den, [1, 13.5, 35], rtol=1e-9)
    np.testing.assert_allclose(num, [37.5], rtol=1e-9)


def test_ideal_motor_current_tf_is_improper_not_zero():
    # ideal motor (no R, L): omega = V/k, so i = J/k^2 dV/dt; this used to be reported as "0"
    p = build({"V": ("VoltageSource", {"V": 24}), "M": ("DCMotor", {"k": 0.6}), "J": ("Inertia", {"J": 0.1}),
               "G": ("Ground", {}), "I": ("CurrentSensor", {}), "A": ("RotPositionSensor", {})},
              [("V.p", "I.p"), ("I.n", "M.p"), ("M.n", "G.p"), ("V.n", "G.p"), ("M.shaft", "J.a"), ("J.a", "A.a")])
    lm = L.linearize(compile_project(p), ["V.V"], ["I.i", "A.phi"])
    assert lm.improper(0, 0) and not lm.improper(1, 0)
    num, den = L.tf_coeffs(lm.tf(0, 0))
    np.testing.assert_allclose(num, [0.1 / 0.36, 0.0], atol=1e-9)
    np.testing.assert_allclose(den, [1.0])
    num, den = L.tf_coeffs(lm.tf(1, 0))
    np.testing.assert_allclose(num, [1 / 0.6], rtol=1e-9)
    np.testing.assert_allclose(den, [1.0, 0.0])
    assert any("improper" in n for n in lm.notes)


def test_linearize_with_override_of_built_in_parameter(tmp_path):
    # the data-file scale is built into the model numerically; linearize() ignored an
    # override of it, so the operating point u0 (and d(u^2)/du = 2 u0) stayed at scale 1
    f = tmp_path / "u.csv"
    f.write_text("time,u\n0,2\n10,2\n")
    p = build({"d": ("DataFromFile", {"file": str(f), "scale": "sc"}),
               "e": ("Expression", {"expression": "input1^2"})},
              [("d.output", "e.input1")], [{"name": "sc", "value": "1"}])
    cm = compile_project(p)
    assert L.linearize(cm, ["d.output"], ["e.output"]).D[0, 0] == pytest.approx(4.0)
    lm = L.linearize(cm, ["d.output"], ["e.output"], overrides={"sc": 3})
    assert lm.u_op[0] == pytest.approx(6.0) and lm.D[0, 0] == pytest.approx(12.0)
