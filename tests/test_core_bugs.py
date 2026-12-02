"""Regression tests for bugs found in the core engine."""
import numpy as np
import pytest

from helpers import build
from bondsim.core.compiler import compile_project, CompileError
from bondsim.core.simulator import simulate


def _sim(spec, conns, settings=None, **kw):
    return simulate(compile_project(build(spec, conns, **kw)), settings or {"t_end": 2})


@pytest.mark.parametrize("shape", ["square", "triangle", "sawtooth", "sine"])
def test_wave_generator_shapes_compile(shape):
    # triangle/sawtooth use floor(); its time derivative made code generation fail
    r = _sim({"w": ("WaveGenerator", {"shape": shape, "frequency": 1}), "g": ("Gain", {})},
             [("w.output", "g.input")], {"t_end": 2, "output_points": 801})
    y = r["g.output"]
    assert y.min() == pytest.approx(-1, abs=0.02) and y.max() == pytest.approx(1, abs=0.02)
    if shape == "triangle":
        assert r.at("g.output", 0.25) == pytest.approx(0.0, abs=1e-9)
        assert r.at("g.output", 0.5) == pytest.approx(1.0, abs=1e-9)
    if shape == "sawtooth":
        assert r.at("g.output", 0.25) == pytest.approx(-0.5, abs=1e-9)


def test_differentiator_of_abs_and_floor():
    # d/dt |sin| = sign(sin) * cos ; sympy produced re()/im() code for Abs of plain symbols
    r = _sim({"a": ("Sine", {"amplitude": 2, "frequency": 0.5}), "b": ("Abs", {}),
              "d": ("Differentiator", {})}, [("a.output", "b.input"), ("b.output", "d.input")])
    exp = np.sign(r["a.output"]) * 2 * np.pi * np.cos(np.pi * r.t)
    np.testing.assert_allclose(r["d.output"], exp, atol=1e-9)
    r = _sim({"a": ("Sine", {}), "b": ("Expression", {"expression": "floor(2*u)"}),
              "d": ("Differentiator", {})}, [("a.output", "b.input1"), ("b.output", "d.input")])
    np.testing.assert_allclose(r["d.output"], 0.0)


def test_ramp_derivative_at_start_is_right_derivative():
    r = _sim({"a": ("Ramp", {"slope": 2, "start_time": 0}), "d": ("Differentiator", {})},
             [("a.output", "d.input")])
    np.testing.assert_allclose(r["d.output"], 2.0)


def test_sign_of_state():
    # sign() of a state crashed: numpy bools cannot be subtracted
    r = _sim({"c": ("Constant", {"value": 1}), "i": ("Integrator", {"initial": -1}),
              "e": ("Expression", {"expression": "sign(u)"})},
             [("c.output", "i.input"), ("i.output", "e.input1")])
    assert r.at("e.output", 0.5) == -1.0 and r.at("e.output", 1.5) == 1.0


@pytest.mark.parametrize("reverse", [False, True])
def test_discrete_loop_with_unit_delay(reverse):
    # y[k] = 0.5 * (1 - y[k-1]); the delay output was read before it was updated,
    # adding an extra sample of delay (each value appeared twice)
    spec = {"r": ("Constant", {}), "e": ("Sum", {"signs": "+-"}),
            "G": ("DiscreteTransferFunction", {"numerator": "[0.5]", "denominator": "[1]", "sample_time": "1"}),
            "U": ("UnitDelay", {"sample_time": "1"})}
    if reverse:
        spec = dict(reversed(list(spec.items())))
    r = _sim(spec, [("r.output", "e.input1"), ("U.output", "e.input2"), ("e.output", "G.input"),
                    ("G.output", "U.input")], {"t_end": 10, "output_points": 11})
    exp = [0.5]
    for _ in range(10):
        exp.append(0.5 * (1 - exp[-1]))
    np.testing.assert_allclose(r["G.output"], exp, atol=1e-12)


def test_sample_instants_do_not_drift():
    # 0.1 summed ten times is 0.9999999999999999, so the sample "at t = 1" missed a step at t = 1
    r = _sim({"s": ("Step", {"start_time": 1.0}), "S": ("Sample", {"sample_time": "0.1"})},
             [("s.output", "S.input")], {"t_end": 2, "output_points": 21})
    np.testing.assert_array_equal(r["S.output"], (np.arange(21) >= 10).astype(float))


def test_overrides_of_built_in_parameters_take_effect():
    # discrete matrices, unit-delay initial values and noise settings are evaluated
    # numerically at compile time; overriding them in simulate/sweep was silently ignored
    from bondsim.core.fitting import sweep
    p = build({"c": ("Constant", {}),
               "D": ("DiscreteTransferFunction", {"numerator": "[Kd]", "denominator": "[1]", "sample_time": "0.1"}),
               "U": ("UnitDelay", {"sample_time": "0.1", "initial": "x0"}),
               "S": ("DiscreteStateSpace", {"A": "[1]", "B": "[0]", "C": "[1]", "D": "[0]",
                                            "x_initial": "[x0]", "sample_time": "0.1"}),
               "n": ("Noise", {"std": "sig"})},
              [("c.output", "D.input"), ("c.output", "U.input"), ("c.output", "S.input")],
              globals_=[{"name": "Kd", "value": "2"}, {"name": "x0", "value": "5"}, {"name": "sig", "value": "0"}])
    cm = compile_project(p)
    rs = sweep(cm, {"t_end": 1}, "Kd", [1, 3])
    assert [r["D.output"][-1] for r in rs] == [1.0, 3.0]
    r = simulate(cm, {"t_end": 1}, {"x0": 9, "sig": 1})
    assert r["U.output"][0] == 9.0 and r["S.output"][-1] == 9.0
    assert np.std(r["n.output"]) > 0.5
    # the model itself is unchanged
    assert simulate(cm, {"t_end": 1})["D.output"][-1] == 2.0


def _eqblock(code):
    return _sim({"s": ("Step", {}), "E": ("EquationBlock", {"code": code})}, [("s.output", "E.input")])


def test_equation_block_statement_over_several_lines():
    r = _eqblock("parameters\n    real k = 2 {N.m/A};\nequations\n    output = k *\n        (input\n         + 1);")
    assert r["E.output"][-1] == pytest.approx(4.0)


def test_implicit_equation_picks_real_root():
    # y^3 + y = 2u has one real and two complex roots; the first (complex) one was used
    r = _eqblock("equations\n    output^3 + output = 2*input;")
    assert r["E.output"][-1] == pytest.approx(1.0)


def test_data_from_file_derivative_matches_interpolation(tmp_path):
    # the derivative used np.gradient (central differences, NaN for repeated times)
    # instead of the slope of the linearly interpolated signal
    fn = tmp_path / "d.csv"
    fn.write_text("time,y\n0,0\n1,1\n2,4\n2,5\n3,5\n")
    r = _sim({"f": ("DataFromFile", {"file": str(fn)}), "d": ("Differentiator", {})},
             [("f.output", "d.input")], {"t_end": 4, "output_points": 9})
    np.testing.assert_allclose(r["d.output"], [1, 1, 3, 3, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(r["f.output"], [0, 0.5, 1, 2.5, 5, 5, 5, 5, 5])


def test_data_file_title_line_with_comma():
    from bondsim.core.datafile import parse_columns
    np.testing.assert_array_equal(parse_columns("Run 3, motor A\ntime\tpos\n0\t1\n1\t2\n"), [[0, 1], [1, 2]])
    np.testing.assert_array_equal(parse_columns("t y\n0,5 1,5\n1,5 2,5\n"), [[0.5, 1.5], [1.5, 2.5]])
    np.testing.assert_array_equal(parse_columns("t;y\n0,5;1,5\n"), [[0.5, 1.5]])


def test_division_by_zero_and_math_errors_are_reported():
    # 0/0 was silently recorded as NaN/inf; sqrt of a negative raised a bare ValueError
    with pytest.raises(CompileError, match="not a finite number"):
        _sim({"a": ("Constant", {"value": 0}), "c": ("Constant", {"value": 0}), "b": ("Divide", {})},
             [("a.output", "b.numerator"), ("c.output", "b.denominator")])
    with pytest.raises(CompileError, match="math error at t = 1"):
        _sim({"a": ("Ramp", {"slope": -1, "initial": 1}), "b": ("Expression", {"expression": "log(u)"})},
             [("a.output", "b.input1")], {"t_end": 2, "method": "rk4"})


def test_sympy_constants_are_not_silently_accepted():
    # an undefined 'I' became sqrt(-1) and 'E' Euler's number instead of an "unknown name" error
    from bondsim.core import expr as ex
    for text in ("2*I", "E*x", "sqrt(-1)"):
        with pytest.raises(ex.ExprError):
            ex.parse(text, {"x": ex.sp.Symbol("x")})
    with pytest.raises(CompileError, match="unknown name 'I'"):
        _sim({"s": ("Step", {}), "g": ("Gain", {"K": "2*I"})}, [("s.output", "g.input")])
    assert ex.parse("e") == ex.sp.E    # the documented lower-case constant still works


def test_explode_submodel_with_port_wired_to_port():
    # an input port wired straight to an output port left dangling connections after explode
    from bondsim.core import model as m
    p = m.Project()
    s = m.new_component(p.main, "Step", (0, 0), "s")
    g = m.new_component(p.main, "Gain", (200, 0), "g")
    sub = m.new_component(p.main, "Submodel", (100, 0), "W")
    pi = m.new_component(sub.active_diagram(), "SignalInPort", (0, 0), "u")
    po = m.new_component(sub.active_diagram(), "SignalOutPort", (100, 0), "y")
    m.connect(sub.active_diagram(), (pi.id, "output"), (po.id, "input"))
    m.connect(p.main, (s.id, "output"), (sub.id, "u"))
    m.connect(p.main, (sub.id, "y"), (g.id, "input"))
    m.explode(p.main, sub.id)
    assert all(c.src[0] in p.main.components and c.dst[0] in p.main.components for c in p.main.connections)
    assert simulate(compile_project(p), {"t_end": 1})["g.output"][-1] == 1.0


def test_implode_shares_port_for_fan_out():
    from bondsim.core import model as m
    p = build({"s": ("Step", {}), "a": ("Gain", {"K": 2}), "b": ("Gain", {"K": 3})},
              [("s.output", "a.input"), ("s.output", "b.input")])
    src = m.implode(p.main, [p.main.by_name("s").id], "Src")
    assert [pd.name for pd in m.port_defs(src)] == ["output_s"]
    p2 = build({"s": ("Step", {}), "a": ("Gain", {"K": 2}), "b": ("Gain", {"K": 3})},
               [("s.output", "a.input"), ("s.output", "b.input")])
    gains = m.implode(p2.main, [p2.main.by_name("a").id, p2.main.by_name("b").id], "G")
    assert [pd.name for pd in m.port_defs(gains)] == ["input_a"]    # one input feeds both gains
    for proj, a, b in ((p, "a.output", "b.output"), (p2, "G.a.output", "G.b.output")):
        r = simulate(compile_project(proj), {"t_end": 1})
        assert (r[a][-1], r[b][-1]) == (2.0, 3.0)


@pytest.mark.parametrize("method", ["euler", "rk4", "rk45", "bdf", "lsoda"])
def test_integration_is_exact_across_step_inputs(method):
    # solvers stepped over the jumps of Pulse/step(): rk4 was off by h/6, rk45 by ~1e-5
    r = _sim({"a": ("Pulse", {"start_time": 0.5, "stop_time": 1.0}), "i": ("Integrator", {}),
              "e": ("Expression", {"expression": "2*step(0.3)"}), "j": ("Integrator", {})},
             [("a.output", "i.input"), ("a.output", "e.input1"), ("e.output", "j.input")],
             {"t_end": 2, "method": method})
    assert r["i.output"][-1] == pytest.approx(0.5, abs=1e-12)
    assert r.at("i.output", 0.75) == pytest.approx(0.25, abs=1e-12)
    assert r["j.output"][-1] == pytest.approx(3.4, abs=1e-12)


def test_derivative_entering_nonlinearly_while_masked_at_start():
    # x' = 1 + x*sin(d/dt(2t)): at x = 0 the dependence on the derivative looked linear,
    # the cached numeric test then used a linearisation for the whole run (2.60 instead of 1.63)
    code = "initialvalues\n x = 0;\nequations\n ddt(x) = 1 + x*sin(input);\n output = x;"
    r = _sim({"r": ("Ramp", {"slope": 2}), "d": ("Differentiator", {}), "E": ("EquationBlock", {"code": code})},
             [("r.output", "d.input"), ("d.output", "E.input")], {"t_end": 1})
    k = np.sin(2.0)
    assert r["E.output"][-1] == pytest.approx((np.exp(k) - 1) / k, rel=1e-6)


def test_transfer_function_empty_denominator_message():
    with pytest.raises(CompileError, match="denominator is empty"):
        _sim({"s": ("Step", {}), "P": ("TransferFunction", {"denominator": "[]"})}, [("s.output", "P.input")])


def test_names_ending_in_digits_are_kept():
    # "Kp2" became "Kp1" when added, pasted or exploded although the name was free
    from bondsim.core import model as m
    p = m.Project()
    assert m.new_component(p.main, "Gain", name="Kp2").name == "Kp2"
    assert m.new_component(p.main, "Gain", name="Kp2").name == "Kp1"
    p2 = build({"s": ("Step", {}), "PID2": ("Gain", {})}, [("s.output", "PID2.input")])
    sub = m.implode(p2.main, [p2.main.by_name("PID2").id], "Ctrl")
    m.explode(p2.main, sub.id)
    assert sorted(c.name for c in p2.main.components.values()) == ["PID2", "s"]


def test_quoted_text_parameter_is_a_clear_compile_error():
    import pytest
    from bondsim.core import expr as ex
    with pytest.raises(ex.ExprError):
        ex.parse("'q'", {})


def test_bad_settings_in_a_file_fall_back_to_defaults(tmp_path):
    import json
    from bondsim.core import model as mdl
    p = mdl.Project(mdl.Diagram(), {"output_points": "x", "t_end": "abc", "rtol": 1e-7})
    path = tmp_path / "bad.bsim"
    p.save(str(path))
    d = json.loads(path.read_text())
    d["settings"] = {"output_points": "x", "t_end": "abc", "rtol": 1e-7}
    path.write_text(json.dumps(d))
    s = mdl.settings_of(mdl.Project.load(str(path)))
    assert s["output_points"] == mdl.DEFAULT_SETTINGS["output_points"]
    assert s["t_end"] == mdl.DEFAULT_SETTINGS["t_end"]
    assert s["rtol"] == 1e-7
