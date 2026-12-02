import numpy as np

from helpers import build
from bondsim.core.compiler import compile_project
from bondsim.core.fitting import fit, sweep
from bondsim.core.simulator import simulate


def motor(R=2.0):
    return build({"V": ("VoltageSource", {"V": 12}), "R": ("Resistor", {"R": R}), "L": ("Inductor", {"L": 0.01}),
                  "M": ("DCMotor", {"k": 0.05}), "J": ("Inertia", {"J": 1e-4}), "b": ("RotationalDamper", {"d": 1e-4}),
                  "G": ("Ground", {}), "S": ("RotVelocitySensor", {})},
                 [("V.p", "R.p"), ("R.n", "L.p"), ("L.n", "M.p"), ("M.n", "G.p"), ("V.n", "G.p"),
                  ("M.shaft", "J.a"), ("J.b", "b.a"), ("J.a", "S.a")])


def test_fit_recovers_resistance_and_friction():
    truth = simulate(compile_project(motor()), {"t_end": 0.5, "output_points": 251},
                     overrides={"b.d": 3e-4})
    rng = np.random.default_rng(0)
    y = truth["S.omega"] + rng.normal(0, 0.05, len(truth.t))
    cm = compile_project(motor(R=3.0))
    res = fit(cm, {"t_end": 0.5}, [("R.R", 3.0, 0.1, 10), ("b.d", 1e-4, 1e-6, 1e-2)], "S.omega", truth.t, y)
    assert abs(res.values["R.R"] - 2.0) < 0.05
    assert abs(res.values["b.d"] - 3e-4) < 2e-5


def test_sweep_labels():
    cm = compile_project(motor())
    rs = sweep(cm, {"t_end": 0.1}, "R.R", [1, 2, 4])
    assert [r.label for r in rs] == ["R.R = 1", "R.R = 2", "R.R = 4"]
    assert rs[0]["S.omega"][-1] > rs[2]["S.omega"][-1]


def test_fit_wheel_friction_not_stopped_by_solver_noise():
    # small DC motor + gearbox + wheel (tiny inertias), pulse input, encoder-quantised angle.
    # With the simulator's default tolerances the finite-difference Jacobian was noise and
    # the fit stopped at b_wheel = 0.00107 (truth 0.0029) while reporting success.
    spec = {"in": ("Pulse", {"amplitude": 6, "start_time": 0.2, "stop_time": 1.2}), "Se": ("MSe", {}),
            "J1": ("One", {}), "R": ("R", {"r": 2.14}), "L": ("I", {"i": 2.78e-3}), "GY": ("GY", {"r": "k_motor"}),
            "J2": ("One", {}), "Jr": ("I", {"i": 1.49e-6}), "br": ("R", {"r": 3.333e-6}),
            "TF": ("TF", {"r": 361 / 5625}), "J3": ("One", {}), "Jw": ("I", {"i": 4.28e-4}),
            "bw": ("R", {"r": "b_wheel"}), "phi": ("Dq", {})}
    conns = [("in.output", "Se.effort"), ("Se.p", "J1.p"), ("J1.p", "R.p"), ("J1.p", "L.p"), ("J1.p", "GY.p1"),
             ("GY.p2", "J2.p"), ("J2.p", "Jr.p"), ("J2.p", "br.p"), ("J2.p", "TF.p1"), ("TF.p2", "J3.p"),
             ("J3.p", "Jw.p"), ("J3.p", "bw.p"), ("J3.p", "phi.p")]
    cm = compile_project(build(spec, conns, [{"name": "k_motor", "value": "2.56e-2"},
                                             {"name": "b_wheel", "value": "9.695e-4"}]))
    truth = simulate(cm, {"t_end": 2.0, "output_points": 501, "rtol": 1e-10, "atol": 1e-14},
                     overrides={"b_wheel": 2.9085e-3, "k_motor": 2.304e-2})
    n = 5625 / 361 * 1024 / (2 * np.pi)
    meas = np.round(truth["phi.q"] * n) / n
    res = fit(cm, {"t_end": 2.0}, [("b_wheel", 9.695e-4, 1e-5, 1e-1), ("k_motor", 2.56e-2, 1e-3, 1e-1)],
              "phi.q", truth.t, meas)
    assert abs(res.values["b_wheel"] / 2.9085e-3 - 1) < 0.02
    assert abs(res.values["k_motor"] / 2.304e-2 - 1) < 0.005
    assert res.rms < 2e-4


def test_fit_ignores_nan_rows_and_unsorted_time():
    truth = simulate(compile_project(motor()), {"t_end": 0.3, "output_points": 151})
    t, y = truth.t.copy(), truth["S.omega"].copy()
    y[10] = np.nan                       # empty CSV cell
    idx = np.random.default_rng(1).permutation(len(t))
    res = fit(compile_project(motor(R=3.0)), {"t_end": 0.3, "method": "rk4", "step": 1e-4},
              [("R.R", 3.0, 0.1, 10)], "S.omega", t[idx], y[idx])
    assert abs(res.values["R.R"] - 2.0) < 1e-3
