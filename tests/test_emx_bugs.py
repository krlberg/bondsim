"""Regression tests for bugs found in the 20-sim (.emx) importer and SIDOPS translation."""
import os

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from bondsim.core.compiler import CompileError, compile_project
from bondsim.core.emx import import_emx
from bondsim.core.simulator import simulate

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")

_HDR = '<?xml version="1.0" encoding="UTF-8"?>\n<Document>\n <Model version="5.1">\n  <Sidops><![CDATA['
_FTR = "]]></Sidops>\n </Model>\n</Document>\n"


def elem(name, ports, code, typ=None):
    """One 20-sim equation submodel, as 20-sim writes it inside 'submodels'."""
    return (f"   {name} 100 100\n    type {typ or name}\n     ports\n      {ports}\n    end;\n"
            f"    implementation eq\n{code}\nimplementation_end;\n")


def write_model(tmp_path, elems, conns="", name="m.emx"):
    sid = ("model 128 184\n type Mainmodel\n end;\n implementation bg\n  submodels\n"
           + "".join(elems) + "  end;\n  connections\n" + conns + "\n  end;\n implementation_end;\n")
    path = tmp_path / name
    path.write_text(_HDR + sid + _FTR)
    return str(path)


def run(path, t_end=2.0):
    proj, rep = import_emx(path)
    cm = compile_project(proj)
    return simulate(cm, {"t_end": t_end}), rep, cm


def run_eq(tmp_path, code, t_end=2.0, ports="signal out y;"):
    r, _, _ = run(write_model(tmp_path, [elem("E", ports, code)]), t_end)
    return r


# ----------------------------------------------------------------------------
# ddt(x, x0) = f  (state equation with initial value, 20-sim manual listing 3.6)


def test_ddt_on_lhs_defines_state_with_initial_value(tmp_path):
    r = run_eq(tmp_path, "variables\n real x;\nequations\n ddt(x, 2) = -x;\n y = x;")
    assert np.allclose(r["E.y"], 2 * np.exp(-r.t), atol=1e-5)


def test_ddt_on_lhs_without_initial_value(tmp_path):
    r = run_eq(tmp_path, "equations\n ddt(y) = 1;")
    assert np.allclose(r["E.y"], r.t, atol=1e-9)


def test_lorenz_example_from_manual():
    r, _, _ = run(os.path.join(FIXTURES, "lorenz.emx"), t_end=1.0)
    a, b, c = 10.0, 28.0, 8.0 / 3.0

    def f(t, s):
        x, y, z = s
        return [a * (y - x), (b - z) * x - y, x * y - c * z]
    ref = solve_ivp(f, (0, 1), [-2, -2, 15], t_eval=r.t, rtol=1e-10, atol=1e-10)
    assert r["Lorenz.x"][0] == -2 and r["Lorenz.z"][0] == 15
    assert np.allclose(r["Lorenz.x_out"], ref.y[0], atol=1e-3)


# ----------------------------------------------------------------------------
# comments and odd text


def test_block_comments_and_slashes_inside_string_comments(tmp_path):
    code = ('parameters\n real a = 2; // gain "x"\n /* block\n comment; real a = 99; */ real b = 3;\n'
            'equations\n "see http://www.20sim.com; or not"\n y = a*b; /* trailing */')
    r = run_eq(tmp_path, code)
    assert np.allclose(r["E.y"], 6)


def test_windows_line_endings_and_tabs(tmp_path):
    code = "parameters\r\n\treal\ta\t=\t1.5e1 {m};\r\nequations\r\n\ty\t=\ta^2 / 3E1;\r\n"
    r = run_eq(tmp_path, code)
    assert np.allclose(r["E.y"], 7.5)


# ----------------------------------------------------------------------------
# if-statements


def test_nested_if_statement_manual_listing_b7(tmp_path):
    code = """variables
 real a, b;
equations
if time < 0.5 then
   a = 1;
   b = 10;
else
   if time > 1.5 then
      a = 2;
      b = 20;
   else
      a = 3;
      b = 30;
   end;
end;
y = a + b;"""
    r = run_eq(tmp_path, code)
    t = r.t
    assert np.allclose(r["E.y"], np.where(t < 0.5, 11, np.where(t > 1.5, 22, 33)))


def test_nested_if_statement_on_one_line(tmp_path):
    code = ("variables\n real a;\nequations\n"
            "if time < 0.5 then if time < 0.25 then a = 1; else a = 2; end; else a = 3; end;\n y = a;")
    r = run_eq(tmp_path, code)
    t = r.t
    assert np.allclose(r["E.y"], np.where(t < 0.25, 1, np.where(t < 0.5, 2, 3)))


def test_if_statement_assigning_in_one_branch_only_is_a_clear_error(tmp_path):
    with pytest.raises(CompileError, match="only one branch"):
        run_eq(tmp_path, "equations\n if time > 1 then\n y = 1;\n end;")


# ----------------------------------------------------------------------------
# SIDOPS sources are linearization inputs


def _freq_resp(lm, s):
    A, B, C, D = (np.asarray(M, dtype=float) for M in (lm.A, lm.B, lm.C, lm.D))
    return (C @ np.linalg.solve(s * np.eye(A.shape[0]) - A, B) + D)[0, 0]


def test_sidops_effort_source_is_a_linearization_input(tmp_path):
    from bondsim.core import linear as L
    se = "parameters\n real effort = 2;\nvariables\n real flow;\nequations\n p.e = effort;\n flow = p.f;"
    ine = "parameters\n real i = 0.5;\nvariables\n real state;\nequations\n state = int(p.e);\n p.f = state / i;"
    res = "parameters\n real r = 4;\nequations\n p.e = r * p.f;"
    one = ("   OneJunction 300 100\n    knot OneJunction\n     ports\n      power knot duplicatable none p [1];\n"
           "    end;\n    implementation eq\nequations\n\tsum (direct (p.e)) = 0;\n\tequal (collect (p.f));\n"
           "implementation_end;\n")
    path = write_model(tmp_path, [elem("Se", "power out p;", se), elem("I", "power in p;", ine),
                                  elem("R", "power in p;", res), one],
                       "   Se\\p => OneJunction\\p;\n   OneJunction\\p => I\\p;\n   OneJunction\\p => R\\p;")
    proj, _ = import_emx(path)
    cm = compile_project(proj)
    assert cm.source_names == ["Se.effort"]
    lm = L.linearize(cm, ["Se.effort"], ["Se.flow"])
    for s in (0.1j, 1j, 10j):
        assert np.isclose(_freq_resp(lm, s), 1 / (0.5 * s + 4))
    r = simulate(cm, {"t_end": 2.0})          # simulation unchanged: flow -> 2/4
    assert np.isclose(r["Se.flow"][-1], 0.5 * (1 - np.exp(-8 * 2)), atol=1e-6)


def test_imported_dc_motor_model_can_be_linearized():
    from test_emx import find_model
    path = find_model("2ndModel.emx")
    from bondsim.core import linear as L
    from bondsim.core import model as m
    proj, _ = import_emx(path)
    motor, _ = m.find_path(proj, "Motor.DCmotor")
    motor.active = "IR"           # k = 0.01, L = 1e-3, R = 2; inertia J = 0.1
    cm = compile_project(proj)
    assert cm.source_names == ["PowerSupply.VoltageSource.VoltageSource.U"]
    lm = L.linearize(cm, cm.source_names, ["omega[Motor.p2.inner]"])
    k, Lm, R, J = 0.01, 1e-3, 2.0, 0.1
    for s in (0.01j, 1j, 100j):
        assert np.isclose(_freq_resp(lm, s), k / ((Lm * s + R) * J * s + k * k))


# ----------------------------------------------------------------------------
# functions, booleans and names


def test_sign_of_time_dependent_value(tmp_path):
    # the generated _sign() failed on numpy floats ("numpy boolean subtract")
    r = run_eq(tmp_path, "equations\n y = sign(time - 1) + round(-time);")
    assert np.allclose(r["E.y"], np.sign(r.t - 1) - np.floor(r.t + 0.5))


def test_boolean_expressions_as_values_and_conditions(tmp_path):
    code = ("variables\n boolean b, c;\nequations\n b = time > 0.5 and time < 1.5;\n"
            " c = not b or time > 1.8;\n y = (if b then 1 else 0 end) + 10 * (if c then 1 else 0 end);")
    r = run_eq(tmp_path, code)
    t = r.t
    b = (t > 0.5) & (t < 1.5)
    c = ~b | (t > 1.8)
    assert np.allclose(r["E.y"], b * 1 + 10 * c)


def test_boolean_parameter_condition(tmp_path):
    r = run_eq(tmp_path, "parameters\n boolean on = false;\nequations\n y = if on then 1 else 2 end;")
    assert np.allclose(r["E.y"], 2)


@pytest.mark.parametrize("code, msg", [
    ("equations\n y = random(1);", "random"),
    ("equations\n y = tdelay(time, 0.1);", "tdelay"),
    ("equations\n y = E;", "unknown name 'E'"),          # was silently e = 2.718
    ("equations\n y = 2*I;", "unknown name 'I'"),         # was sqrt(-1)
    ("parameters\n real global K;\nequations\n y = K;", "K"),
])
def test_unknown_names_and_functions_are_clear_errors(tmp_path, code, msg):
    with pytest.raises(CompileError, match=msg):
        run_eq(tmp_path, code)


def test_global_parameter_shared_between_equation_models(tmp_path):
    # 20-sim manual listing 3.5: 'real global L = 1;' declares, 'real global K;' uses
    a = elem("A", "signal out y;", "parameters\n real global K = 3 {m};\nequations\n y = K;")
    b = elem("B", "signal out y;", "parameters\n real global K;\nequations\n y = 2*K;")
    r, rep, _ = run(write_model(tmp_path, [a, b]))
    assert np.allclose(r["A.y"], 3) and np.allclose(r["B.y"], 6)   # B.y was silently 0


def test_comma_separated_declarations(tmp_path):
    code = ("parameters\n real a = 1, b = 2 {frequency, rad/s};\nvariables\n real hidden p1, p2;\n"
            "equations\n y = p1 + p2;\n p1 = a;\n p2 = b;")
    r = run_eq(tmp_path, code)
    assert np.allclose(r["E.y"], 3)


def test_initial_equations_are_evaluated_once(tmp_path):
    # manual 3.3.4: initial equations are computed only at the start; 'x0 = time + 1'
    # used to be evaluated during the whole run (y = time + 1 instead of 1)
    code = ("parameters\n real a = 2;\nvariables\n real x0, k, b;\ninitialequations\n"
            " b = k * 3;\n k = a + 1;\n x0 = time + 1;\nequations\n y = x0 + int(b);")
    r = run_eq(tmp_path, code)
    assert np.allclose(r["E.y"], 1 + 9 * r.t)
    assert np.allclose(r["E.b"], 9)


def test_element_with_a_single_specification_is_imported(tmp_path):
    spec = ("   W 100 100\n\t\t\tspecifications active 'A'\n\t\t\t\tspecification 'A'\n type W\n  ports\n"
            "   signal out y;\n end;\n implementation eq\nequations\n\ty = 1 + time;\nimplementation_end;\n"
            "specification_end;\n\t\t\tend;\n")
    r, rep, _ = run(write_model(tmp_path, [spec]))      # was dropped: 'no implementation found'
    assert not rep.warnings
    assert np.allclose(r["W.y"], 1 + r.t)


def test_port_declarations_with_types_lists_and_effort_flow_on_iconic_ports(tmp_path):
    src = elem("S", "signal out a, b;", "equations\n a = 2;\n b = 3;")
    use = elem("M", "signal real in u1, u2; signal real out y;", "equations\n y = u1 * u2;")
    ts = elem("TS", "rotation out p;", "equations\n p.e = 2;")              # torque 2
    inertia = elem("In", "rotation in p;", "variables\n real phi;\nequations\n p.f = int(p.e / 0.5);\n"
                   " phi = int(p.omega);")
    path = write_model(tmp_path, [src, use, ts, inertia],
                       "   S\\a -> M\\u1;\n   S\\b -> M\\u2;\n   TS\\p => In\\p;")
    r, _, _ = run(path)
    assert np.allclose(r["M.y"], 6)
    assert np.allclose(r["In.phi"], 2 * r.t ** 2)     # omega = 4 t


def test_final_equations_are_ignored_with_a_warning(tmp_path):
    r, _, cm = run(write_model(tmp_path, [elem("E", "signal out y;", "equations\n y = 1;\nfinalequations\n y = 5;")]))
    assert np.allclose(r["E.y"], 1)
    assert any("finalequations" in w for w in cm.warnings)


def test_implicit_ddt_of_a_variable_filtered_pid(tmp_path):
    # 'beta*tauD*ddt(uD) + uD = ...' failed with 'derivative of a derivative'
    pid = ("parameters\n real kp = 2.0;\n real tauD = 0.5 {s};\n real beta = 0.1;\n real tauI = 1.0 {s};\n"
           "variables\n real hidden uD, uI, error;\nequations\n error = SP - MV;\n"
           " beta*tauD*ddt(uD) + uD = kp*tauD*ddt(error);\n uI = int(kp*error/tauI);\n"
           " output = kp*error + uD + uI;")
    path = write_model(tmp_path, [elem("S", "signal out output;", "equations\n output = sin(3*time);"),
                                  elem("Z", "signal out output;", "equations\n output = 0;"),
                                  elem("C", "signal in SP; signal in MV; signal out output;", pid, "PID")],
                       "   S\\output -> C\\SP;\n   Z\\output -> C\\MV;")
    r, _, _ = run(path)
    kp, tauD, beta, tauI = 2, 0.5, 0.1, 1

    def f(t, x):
        return [(kp * tauD * 3 * np.cos(3 * t) - x[0]) / (beta * tauD), kp * np.sin(3 * t) / tauI]
    ref = solve_ivp(f, (0, 2), [0, 0], t_eval=r.t, rtol=1e-10, atol=1e-12)
    assert np.allclose(r["C.output"], kp * np.sin(3 * r.t) + ref.y[0] + ref.y[1], atol=1e-5)


def test_unsupported_graphical_model_content_is_reported(tmp_path):
    path = write_model(tmp_path, [elem("E", "signal out y;", "equations\n y = 1;")], "   E\\y ~> nowhere;")
    text = open(path).read().replace(" implementation bg\n", " implementation bg\n  parameters\n   real K = 7;\n", 1)
    open(path, "w").write(text)
    _, rep = import_emx(path)
    assert any("real K = 7" in w for w in rep.warnings)          # was dropped silently
    assert any("nowhere" in w for w in rep.warnings)


def test_predefined_constant_g_n(tmp_path):
    r = run_eq(tmp_path, "parameters\n real m = 2;\nequations\n y = m * g_n;")
    assert np.allclose(r["E.y"], 2 * 9.80665)
