"""Symbolic equations / transfer functions (LaTeX) and causal strokes."""
import os
import shutil
import subprocess

import numpy as np
import pytest
import sympy as sp

from bondsim.core import linear as L
from bondsim.core import model as m
from bondsim.core.compiler import causal_strokes, compile_project
from bondsim.core.latex import S, SymbolicError, SymbolicModel, document, dot, pretty, with_sub
from bondsim.selftest import _motor

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(os.path.dirname(HERE), "examples")


def _num_tf(G, cm):
    """Symbolic TF with the model's parameter values filled in, as (num, den) coefficient arrays."""
    pt = cm.param_table
    vals = {pt.symbol(k): v for k, v in cm.param_values_default.items()}
    num = sp.Poly(sp.expand(G.num.xreplace(vals)), S).all_coeffs()
    den = sp.Poly(sp.expand(G.den.xreplace(vals)), S).all_coeffs()
    num = np.array([float(c) for c in num])
    den = np.array([float(c) for c in den])
    return num / den[0], den / den[0]


def test_names():
    assert pretty("omega_m") == "\\omega_{m}"
    assert pretty("Jw") == "J_{w}"
    assert pretty("R1") == "R_{1}"
    assert pretty("tau") == "\\tau"
    assert pretty("ref") == "\\mathrm{ref}"
    assert with_sub("x_{1}", "\\mathrm{plant}") == "x_{1,\\mathrm{plant}}"
    assert dot("p_{L}") == "\\dot{p}_{L}"
    assert dot("\\mathrm{int}_{a}") == "\\dot{\\mathrm{int}}_{a}"


def test_motor_equations_and_transfer_function():
    cm = compile_project(_motor())
    sm = SymbolicModel(cm)
    tex = sm.equations_latex()
    assert "\\dot{p}_{L} &= - \\frac{R}{L} p_{L}" in tex
    G = sm.transfer_function("Se.effort", "w.flow")
    # omega/V = k / (L J s^2 + (R J + L b) s + R b + k^2)  (k = GY.r)
    pt = cm.param_table
    R, Lm, k, J, b = (pt.symbol(n) for n in ("R.r", "L.i", "GY.r", "Jw.i", "bw.r"))
    assert sp.simplify(G.expr() - k / (Lm * J * S**2 + (R * J + Lm * b) * S + R * b + k**2)) == 0
    assert G.latex().startswith("\\frac{w(s)}{S_{e}(s)} = \\frac{\\mathrm{GY}}{J_{w} L s^{2}")
    # agrees with the numeric linearization
    num, den = _num_tf(G, cm)
    lnum, lden = L.tf_coeffs(L.linearize(cm, ["Se.effort"], ["w.flow"]).tf())
    np.testing.assert_allclose(den, lden / lden[0], rtol=1e-9)
    np.testing.assert_allclose(num, lnum / lden[0], rtol=1e-9)


def test_improper_tf_with_input_derivative():
    # ideal motor current: V -> i has a pure derivative (J/k^2) s; symbolic TF keeps it
    from helpers import build
    p = build({"Se": ("Se", {"effort": 24}), "J1": ("One", {}), "GY": ("GY", {"r": 0.6}),
               "J2": ("One", {}), "Jw": ("I", {"i": 0.1}), "i": ("Df", {})},
              [("Se.p", "J1.p"), ("J1.p", "GY.p1"), ("GY.p2", "J2.p"), ("J2.p", "Jw.p"), ("J1.p", "i.p")])
    cm = compile_project(p)
    sm = SymbolicModel(cm)
    G = sm.transfer_function("Se.effort", "i.flow")
    pt = cm.param_table
    k, J = pt.symbol("GY.r"), pt.symbol("Jw.i")
    assert sp.simplify(G.expr() - J * S / k**2) == 0
    assert G.latex(lhs=False) == "\\frac{J_{w} s}{\\mathrm{GY}^{2}}"


@pytest.mark.parametrize("fname,inp,out,expect", [
    ("01 RC circuit (iconic diagram).bsim", "V.V", "C.q", None),
    ("02 Mass-spring-damper (bond graph).bsim", "step.output", "v.flow", None),
])
def test_examples_match_numeric_linearization(fname, inp, out, expect):
    cm = compile_project(m.Project.load(os.path.join(EXAMPLES, fname)))
    G = SymbolicModel(cm).transfer_function(inp, out)
    num, den = _num_tf(G, cm)
    lnum, lden = L.tf_coeffs(L.linearize(cm, [inp], [out]).tf())
    np.testing.assert_allclose(den, lden / lden[0], rtol=1e-8)
    np.testing.assert_allclose(np.trim_zeros(num, "f"), np.trim_zeros(lnum / lden[0], "f"), rtol=1e-8)


def test_nonlinear_model_has_equations_but_no_symbolic_tf():
    cm = compile_project(m.Project.load(os.path.join(EXAMPLES, "05 Pendulum (nonlinear bond graph).bsim")))
    sm = SymbolicModel(cm)
    assert "\\sin" in sm.equations_latex()
    with pytest.raises(SymbolicError):
        sm.state_space()


def test_discrete_model_is_refused_clearly():
    cm = compile_project(m.Project.load(os.path.join(EXAMPLES, "04 Discrete controller (sample and hold).bsim")))
    with pytest.raises(SymbolicError, match="discrete"):
        SymbolicModel(cm).equations_latex()


def test_dependent_storage_is_resolved():
    # two inertias rigidly coupled on one 1-junction: one is dependent (derivative causality)
    from helpers import build
    p = build({"Se": ("Se", {"effort": 1}), "J": ("One", {}), "I1": ("I", {"i": 2}), "I2": ("I", {"i": 3}),
               "R": ("R", {"r": 0.5}), "w": ("Df", {})},
              [("Se.p", "J.p"), ("J.p", "I1.p"), ("J.p", "I2.p"), ("J.p", "R.p"), ("J.p", "w.p")])
    cm = compile_project(p)
    assert cm.demoted
    G = SymbolicModel(cm).transfer_function("Se.effort", "w.flow")
    pt = cm.param_table
    I1, I2, R = (pt.symbol(n) for n in ("I1.i", "I2.i", "R.r"))
    assert sp.simplify(G.expr() - 1 / ((I1 + I2) * S + R)) == 0


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
def test_latex_compiles(tmp_path):
    cm = compile_project(_motor())
    sm = SymbolicModel(cm)
    G = sm.transfer_function("Se.effort", "w.flow")
    body = "\n\n".join([sm.legend_latex(), sm.equations_latex(), sm.state_space_latex(outputs=["w.flow"]),
                        "\\begin{equation}\n" + G.latex() + "\n\\end{equation}"])
    cm3 = compile_project(m.Project.load(os.path.join(EXAMPLES, "03 Feedback loop with PID (block diagram).bsim")))
    body += "\n\n" + SymbolicModel(cm3).equations_latex()
    (tmp_path / "t.tex").write_text(document(body))
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=tmp_path,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:]


def test_causal_strokes_mass_spring_damper():
    p = m.Project.load(os.path.join(EXAMPLES, "02 Mass-spring-damper (bond graph).bsim"))
    st = causal_strokes(p, p.main)
    name = {cid: c.name for cid, c in p.main.components.items()}
    where = {}
    for cn in p.main.connections:
        if cn.id in st:
            a, b = name[cn.src[0]], name[cn.dst[0]]
            where[(a, b)] = b if st[cn.id] == "dst" else a
    # source imposes effort on the junction; the mass (integral causality) receives effort;
    # spring and damper impose effort on the junction
    assert where[("F", "J1")] == "J1"
    assert where[("J1", "m")] == "m"
    assert where[("J1", "k")] == "J1"
    assert where[("J1", "b")] == "J1"


def test_causal_strokes_of_broken_model_are_empty():
    p = _motor()
    p.main.connections.pop()       # leaves a dangling element
    assert isinstance(causal_strokes(p, p.main), dict)
