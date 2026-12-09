import os
import shutil
import subprocess

import numpy as np
import pytest

from helpers import build
from bondsim.core import model as m
from bondsim.core.codegen_c import export_c, write
from bondsim.core.compiler import compile_project
from bondsim.core.simulator import simulate

CC = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
MAKE = shutil.which("make") or shutil.which("mingw32-make")
pytestmark = pytest.mark.skipif(CC is None or MAKE is None, reason="no C compiler or make")


def run_c(res, tmp_path, *args):
    folder = write(res, str(tmp_path / res.name))
    subprocess.run([MAKE, "-s", f"CC={CC}"], cwd=folder, check=True, capture_output=True)
    out = subprocess.run([os.path.join(folder, f"{res.name}_test"), *map(str, args)], cwd=folder,
                         check=True, capture_output=True, text=True).stdout
    data = np.loadtxt(out.splitlines()[1:], delimiter=",", ndmin=2)
    return out.splitlines()[0].split(","), data


def motor():
    return build({"V": ("VoltageSource", {"V": 24}), "R": ("Resistor", {"R": 2}), "L": ("Inductor", {"L": 0.16}),
                  "M": ("DCMotor", {"k": 0.6}), "J": ("Inertia", {"J": 0.1}), "b": ("RotationalDamper", {"d": 0.1}),
                  "G": ("Ground", {}), "S": ("RotVelocitySensor", {})},
                 [("V.p", "R.p"), ("R.n", "L.p"), ("L.n", "M.p"), ("M.n", "G.p"), ("V.n", "G.p"),
                  ("M.shaft", "J.a"), ("J.b", "b.a"), ("J.a", "S.a")])


def test_motor_c_matches_python(tmp_path):
    p = motor()
    res = export_c(p, "motor", outputs=["S.omega", "L.i"], max_step=1e-3)
    hdr, data = run_c(res, tmp_path, 2.0, 0.01)
    r = simulate(compile_project(p), {"t_end": 2.0, "method": "rk4", "step": 1e-3, "output_points": 201})
    np.testing.assert_allclose(data[:, 1], r["S.omega"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(data[:, 2], r["L.i"], rtol=1e-6, atol=1e-6)


def test_discrete_controller_submodel_export(tmp_path):
    # controller submodel: error -> sample -> discrete PI -> output, input left unconnected
    p = build({"e": ("Gain", {"K": 1}), "S": ("Sample", {}),
               "C": ("DiscreteTransferFunction", {"numerator": "[2 -1.9]", "denominator": "[1 -1]",
                                                   "sample_time": "0.01"})},
              [("e.output", "S.input"), ("S.output", "C.input")])
    sub = m.implode(p.main, [c.id for c in p.main.components.values()], "Ctrl")
    inner = sub.active_diagram()
    pin = m.new_component(inner, "SignalInPort", (0, 0), "err")
    pout = m.new_component(inner, "SignalOutPort", (300, 0), "u")
    m.connect(inner, (pin.id, "output"), (inner.by_name("e").id, "input"))
    m.connect(inner, (inner.by_name("C").id, "output"), (pout.id, "input"))
    res = export_c(p, "ctrl", submodel="Ctrl")
    assert res.inputs == ["err"] and res.outputs == ["u"]
    hdr, data = run_c(res, tmp_path, 0.05, 0.01, 1.0)
    # constant error 1: PI y[k] = y[k-1] + 2 e[k] - 1.9 e[k-1]  ->  2, 2.1, 2.2, ...
    # (the value after each step is the controller output computed at the start of that step)
    np.testing.assert_allclose(data[1:5, 1], [2.0, 2.1, 2.2, 2.3], atol=1e-12)


def _compilers():
    import glob
    found = [CC]
    # a real gcc (Raspberry Pi toolchain) warns about things clang does not
    for g in ["gcc"] + sorted(glob.glob("/opt/homebrew/bin/gcc-[0-9]*")) + sorted(glob.glob("/usr/bin/gcc-[0-9]*")):
        path = shutil.which(g) or (g if os.path.exists(g) else None)
        if path and path not in found:
            found.append(path)
    return found


def sampled_loop():
    return build({"ref": ("Step", {"amplitude": 1}), "e": ("Sum", {"signs": "+-"}), "AD": ("Sample", {}),
                  "C": ("DiscreteTransferFunction", {"numerator": "[4 -3.6]", "denominator": "[1 -0.6]"}),
                  "DA": ("Hold", {}), "P": ("TransferFunction", {"numerator": "[1]", "denominator": "[1 1 0]"})},
                 [("ref.output", "e.input1"), ("e.output", "AD.input"), ("AD.output", "C.input"),
                  ("C.output", "DA.input"), ("DA.output", "P.input"), ("P.output", "e.input2")])


def discrete_only():
    # no continuous states: derivs() was unused
    return build({"c": ("Constant", {}), "U": ("UnitDelay", {"sample_time": "0.1"})}, [("c.output", "U.input")])


@pytest.mark.parametrize("which", ["motor", "sampled", "discrete_only"])
def test_exported_c_compiles_without_warnings(tmp_path, which):
    # unused dmat/dinp/solve/border (clang -Wall) and gcc -O2 -Wmaybe-uninitialized in
    # sample_blocks made the documented `make` noisy
    p = {"motor": motor, "sampled": sampled_loop, "discrete_only": discrete_only}[which]()
    res = export_c(p, "mdl")
    folder = write(res, str(tmp_path / "mdl"))
    for cc in _compilers():
        r = subprocess.run([cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic", "-Werror", "-c", "mdl.c",
                            "-o", os.devnull], cwd=folder, capture_output=True, text=True)
        assert r.returncode == 0, f"{cc}: {r.stderr}"


def test_export_names_are_valid_c(tmp_path):
    from bondsim.core.codegen_c import _cident
    assert _cident("ω-motor") == "motor_model"
    assert _cident("double") == "double_model"     # double_t is a <math.h> typedef
    assert _cident("3pid") == "m_3pid"
    res = export_c(motor(), "double", outputs=["S.omega"])
    hdr, data = run_c(res, tmp_path, 0.1, 0.01)
    assert res.name == "double_model" and data.shape == (11, 2)


def test_differentiated_external_input_warns():
    # a pure differentiator on an exported input silently gave output 0 in C
    p = build({"e": ("Gain", {"K": 1}), "d": ("Differentiator", {}), "k": ("Gain", {"K": 2})},
              [("e.output", "d.input"), ("d.output", "k.input")])
    sub = m.implode(p.main, [c.id for c in p.main.components.values()], "Ctrl")
    inner = sub.active_diagram()
    pin = m.new_component(inner, "SignalInPort", (0, 0), "err")
    pout = m.new_component(inner, "SignalOutPort", (300, 0), "u")
    m.connect(inner, (pin.id, "output"), (inner.by_name("e").id, "input"))
    m.connect(inner, (inner.by_name("k").id, "output"), (pout.id, "input"))
    res = export_c(p, "ctrl", submodel="Ctrl")
    assert any("differentiated" in w for w in res.warnings)
    assert "differentiated" in res.files["README.txt"]


def _c_vs_py(tmp_path, p, outputs, t_end, dt, name):
    res = export_c(p, name, outputs=outputs, max_step=1e-3)
    _hdr, data = run_c(res, tmp_path, t_end, dt)
    r = simulate(compile_project(p), {"t_end": t_end, "method": "rk4", "step": 1e-3,
                                      "output_points": int(round(t_end / dt)) + 1})
    return data, r


@pytest.mark.parametrize("reverse", [False, True])
def test_c_discrete_loop_with_unit_delay(tmp_path, reverse):
    # y[k] = 0.5 (1 - y[k-1]): the delay output was read before it was updated,
    # so every value appeared twice (same bug as in the simulator)
    spec = {"r": ("Constant", {}), "e": ("Sum", {"signs": "+-"}),
            "G": ("DiscreteTransferFunction", {"numerator": "[0.5]", "denominator": "[1]", "sample_time": "1"}),
            "U": ("UnitDelay", {"sample_time": "1"})}
    if reverse:
        spec = dict(reversed(list(spec.items())))
    p = build(spec, [("r.output", "e.input1"), ("U.output", "e.input2"), ("e.output", "G.input"),
                     ("G.output", "U.input")])
    data, r = _c_vs_py(tmp_path, p, ["G.output"], 10, 1.0, "dloop")
    exp = [0.5]
    for _ in range(10):
        exp.append(0.5 * (1 - exp[-1]))
    np.testing.assert_allclose(r["G.output"], exp, atol=1e-12)
    # C reports after each step the value computed at the start of that step
    np.testing.assert_allclose(data[1:, 1], exp[:-1], atol=1e-12)


def test_c_sample_instants_do_not_drift(tmp_path):
    # 0.1 summed ten times is 0.9999999999999999: the sample "at t = 1" missed the step at t = 1
    p = build({"s": ("Step", {"start_time": 1.0}), "S": ("Sample", {"sample_time": "0.1"})},
              [("s.output", "S.input")])
    data, r = _c_vs_py(tmp_path, p, ["S.output"], 2.0, 0.1, "drift")
    np.testing.assert_array_equal(r["S.output"], (np.arange(21) >= 10).astype(float))
    np.testing.assert_array_equal(data[1:, 1], (np.arange(20) >= 10).astype(float))


@pytest.mark.parametrize("case", ["triangle", "sawtooth", "abs"])
def test_c_export_of_floor_and_abs_derivatives(tmp_path, case):
    # sp.diff gave Derivative(floor)/re()/im() terms that could not be exported
    if case == "abs":
        p = build({"a": ("Sine", {"amplitude": 2, "frequency": 0.5}), "b": ("Abs", {}),
                   "d": ("Differentiator", {}), "i": ("Integrator", {})},
                  [("a.output", "b.input"), ("b.output", "d.input"), ("d.output", "i.input")])
        outs = ["d.output", "b.output"]
    else:
        p = build({"w": ("WaveGenerator", {"shape": case, "frequency": 1}), "d": ("Differentiator", {}),
                   "i": ("Integrator", {})},
                  [("w.output", "d.input"), ("d.output", "i.input")])
        outs = ["d.output", "w.output"]
    data, r = _c_vs_py(tmp_path, p, outs, 1.95, 0.013, "deriv")   # grid avoids the kinks
    for j, o in enumerate(outs):
        np.testing.assert_allclose(data[:, j + 1], r[o], atol=1e-6)


def test_c_integrates_up_to_step_inputs(tmp_path):
    # the simulator integrates exactly up to a step/pulse edge; the C code stepped over it
    # (RK4 error ~1e-3 for a step at t = 0.5 on the grid, larger off the grid)
    p = build({"s": ("Pulse", {"amplitude": 3, "start_time": 0.5047, "stop_time": 1.2311}),
               "i1": ("Integrator", {}), "i2": ("Integrator", {})},
              [("s.output", "i1.input"), ("i1.output", "i2.input")])
    data, r = _c_vs_py(tmp_path, p, ["i1.output", "i2.output"], 2.0, 0.01, "brk")
    np.testing.assert_allclose(data[:, 1], r["i1.output"], atol=1e-10)
    np.testing.assert_allclose(data[:, 2], r["i2.output"], atol=1e-10)
    assert abs(data[-1, 1] - 3 * (1.2311 - 0.5047)) < 1e-10
