"""GUI tests for the linear analysis / control design windows (offscreen Qt)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from test_core import bg_motor  # noqa: E402
from bondsim.core import linear as L  # noqa: E402
from bondsim.core import matlab as mlab  # noqa: E402
from bondsim.core.compiler import compile_project  # noqa: E402
from bondsim.core.simulator import simulate  # noqa: E402
from bondsim.gui.session import Session  # noqa: E402
from bondsim.gui.linwindow import (  # noqa: E402
    ControlDesignDialog, DiscretizeDialog, LinearizationDialog, parse_matrix, parse_poles,
)

R, LV, KM, J, B = 2.0, 0.16, 0.6, 0.1, 0.1
EXP_DEN = np.array([LV * J, R * J + LV * B, R * B + KM * KM])


def feed_inputs(project, comp, value=1.0):
    """Drive every input of an inserted block with a Constant (unconnected inputs are errors)."""
    from bondsim.core import model as mdl
    for i, pd in enumerate(p for p in mdl.port_defs(comp) if p.kind == "in"):
        c = mdl.new_component(project.main, "Constant", (comp.pos[0] - 120, comp.pos[1] + 60 * i))
        c.params["value"] = str(value)
        mdl.connect(project.main, (c.id, "output"), (comp.id, pd.name))


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def motor_dialog(app):
    s = Session(bg_motor())
    dlg = LinearizationDialog(s)
    dlg.set_inputs(["Se.effort"])
    dlg.set_outputs(["w.flow"])
    lm = dlg.linearize()
    assert lm is not None, dlg.status.text()
    yield s, dlg
    dlg.close()


def test_linearize_tf_matches_analytic(motor_dialog):
    _s, dlg = motor_dialog
    num, den = L.tf_coeffs(dlg.tf())
    np.testing.assert_allclose(den, EXP_DEN / EXP_DEN[0], rtol=1e-6)
    # spurious ~1e-15 leading numerator coefficient must be gone
    assert len(num) == 1
    np.testing.assert_allclose(num, [KM / EXP_DEN[0]], rtol=1e-6)
    txt = dlg.tf_plain_text()
    assert "den = [1 13.5 35]" in txt
    assert "Se.effort" in txt and "w.flow" in txt
    # state space tab filled
    assert dlg.mA.rowCount() == 2 and dlg.mB.columnCount() == 1
    assert "Controllable" in dlg.ss_info.toPlainText()


def test_mimo_pairs_and_names(app):
    s = Session(bg_motor())
    dlg = LinearizationDialog(s)
    assert "Se.effort" in dlg.in_list.names() and "w.flow" in dlg.out_list.names()
    dlg.set_inputs(["Se.effort"])
    dlg.set_outputs(["w.flow", "f:L"])
    lm = dlg.linearize()
    assert lm.C.shape == (2, 2) and dlg.pair_combo.count() == 2
    dlg.select_pair(lm.outputs.index("f:L"), 0)
    # current = V / (L s + R + k^2/(J s + b))  -> (J s + b) / (L J s^2 + ...)
    num, den = L.tf_coeffs(dlg.tf())
    np.testing.assert_allclose(num / num[0], [1, B / J], rtol=1e-6)
    np.testing.assert_allclose(den, EXP_DEN / EXP_DEN[0], rtol=1e-6)
    # no outputs -> friendly error, no exception
    dlg.set_outputs([])
    assert dlg.linearize() is None and "output" in dlg.status.text()
    dlg.close()


def test_root_locus_probe_and_closed_loop(motor_dialog):
    _s, dlg = motor_dialog
    dlg.tabs.setCurrentIndex(3)
    dlg.draw_rlocus()
    # closed-loop char. poly: s^2 + 13.5 s + 35 + 37.5 k ; for k = 2: -6.75 +- j sqrt(110 - 6.75^2)
    s = complex(-6.75, np.sqrt(110 - 6.75 ** 2))
    k = dlg.probe(s)
    assert abs(k - 2.0) < 1e-3
    assert abs(L.root_locus_gain(dlg.tf(), s) - 2.0) < 1e-9
    cl = dlg.closed_loop_poles()
    np.testing.assert_allclose(sorted(cl.imag), [-s.imag, s.imag], rtol=1e-3)
    # click slightly off the locus snaps to it
    k2 = dlg.probe(s + 0.05)
    assert abs(k2 - 2.0) < 0.05
    # gain field
    dlg.k_edit.setText("4")
    dlg._k_edited()
    assert dlg.k == 4.0
    np.testing.assert_allclose(sorted(np.real(dlg.closed_loop_poles())), [-6.75, -6.75], atol=1e-9)


def test_closed_loop_step(motor_dialog):
    _s, dlg = motor_dialog
    dlg.set_gain(2.0)
    data = dlg.step_data(tend=4.0)
    t, y = data["closed"]
    # final value k*H(0)/(1+k*H(0)) with H(0) = 37.5/35
    h0 = 37.5 / 35
    assert abs(y[-1] - 2 * h0 / (1 + 2 * h0)) < 1e-3
    t, yo = data["open"]
    assert abs(yo[-1] - h0) < 1e-3
    dlg.tabs.setCurrentIndex(4)
    dlg.draw_step()
    assert dlg.step_table.rowCount() == 2
    assert dlg.step_table.item(1, 0).text().startswith("Closed loop")
    # ramp: closed loop has finite tracking error growing (type 0) -> large error
    dlg.st_ramp.setChecked(True)
    assert "error" in dlg.step_table.item(0, 5).text()


def test_bode_nyquist_draw(motor_dialog):
    _s, dlg = motor_dialog
    for i in (2, 5):
        dlg.tabs.setCurrentIndex(i)
    dlg.draw_bode()
    dlg.bode_hz.setChecked(True)
    assert len(dlg.bode_plot.fig.axes) == 2
    dlg.draw_nyquist()
    assert len(dlg.nyq_plot.fig.axes) == 1


def test_insert_as_block(motor_dialog):
    s, dlg = motor_dialog
    n0 = len(s.project.main.components)
    comp = dlg.insert_block()
    assert comp.type == "TransferFunction"
    assert len(s.project.main.components) == n0 + 1
    num = parse_matrix(comp.params["numerator"]).ravel()
    den = parse_matrix(comp.params["denominator"]).ravel()
    np.testing.assert_allclose(den, EXP_DEN / EXP_DEN[0], rtol=1e-9)
    # still compiles; feed the block from the motor speed and check its DC gain
    from bondsim.core import model as mdl
    src = mdl.new_component(s.project.main, "Constant", (0, 300), "c1")
    src.params["value"] = "2"
    mdl.connect(s.project.main, (src.id, "output"), (comp.id, "input"))
    s.mark_changed()
    cm = s.compile()
    r = simulate(cm, {"t_end": 5})
    assert abs(r[f"{comp.name}.output"][-1] - 2 * num[-1] / den[-1]) < 1e-3


def test_insert_mimo_statespace(app):
    s = Session(bg_motor())
    dlg = LinearizationDialog(s)
    dlg.set_inputs(["Se.effort"])
    dlg.set_outputs(["w.flow", "f:L"])
    lm = dlg.linearize()
    comp = dlg.insert_block()
    assert comp.type == "StateSpace"
    feed_inputs(s.project, comp)
    r = simulate(compile_project(s.project), {"t_end": 6})
    port = f"{comp.name}.output{lm.outputs.index('w.flow') + 1}"
    assert abs(r[port][-1] - r["w.flow"][-1] / 24) < 1e-3
    dlg.close()


def test_export_matlab(motor_dialog, tmp_path):
    _s, dlg = motor_dialog
    p = dlg.export_matlab(str(tmp_path / "lin"))
    txt = open(p).read()
    assert p.endswith(".m") and "ss(A, B, C, D)" in txt
    assert "Se.effort" in dlg.copy_text()


def test_operating_point_from_result(app):
    s = Session(bg_motor())
    s.add_result(simulate(s.compile(), {"t_end": 2}))
    dlg = LinearizationDialog(s)
    assert dlg.op_result.isEnabled()
    dlg.set_inputs(["Se.effort"])
    dlg.set_outputs(["w.flow"])
    dlg.op_result.setChecked(True)
    dlg.op_time.setValue(1.0)
    lm = dlg.linearize()
    assert lm is not None and abs(lm.op_time - 1.0) < 1e-12
    dlg.close()


def test_compile_error_is_shown(app):
    from helpers import build
    p = build({"V": ("VoltageSource", {}), "R": ("Resistor", {})}, [("V.p", "R.p"), ("V.n", "R.n")])
    s = Session(p)
    dlg = LinearizationDialog(s)
    assert "does not compile" in dlg.status.text()
    assert dlg.linearize() is None
    dlg.close()


def test_open_dialogs_from_linearization(motor_dialog):
    s, dlg = motor_dialog
    cd = dlg.open_control_design()
    assert isinstance(cd, ControlDesignDialog)
    np.testing.assert_allclose(cd.A, dlg.lm.A)
    cd.close()


# ----------------------------------------------------------------------------- parsing


def test_parsers():
    np.testing.assert_allclose(parse_matrix("[1 2; 3 4]"), [[1, 2], [3, 4]])
    np.testing.assert_allclose(parse_matrix("A = [1, -2\n 3 -4];"), [[1, -2], [3, -4]])
    np.testing.assert_allclose(parse_matrix("[1 - 2 3]"), [[-1, 3]])
    np.testing.assert_allclose(parse_matrix("[1e-3 2*pi]"), [[1e-3, 2 * np.pi]])
    assert parse_matrix("[]").size == 0
    p = parse_poles("-2+1j, -2-1j, -5, -6")
    np.testing.assert_allclose(p, [-2 + 1j, -2 - 1j, -5, -6])
    np.testing.assert_allclose(parse_poles("[-1 -2 -3]"), [-1, -2, -3])
    np.testing.assert_allclose(parse_poles("-3±2i"), [-3 + 2j, -3 - 2j])
    with pytest.raises(ValueError):
        parse_poles("-2+1j, -5")
    with pytest.raises(ValueError):
        parse_matrix("[1 2; 3]")


# ----------------------------------------------------------------------------- control design

A2 = np.array([[0.0, 1.0], [2.0, -1.0]])      # unstable
B2 = np.array([[0.0], [1.0]])
C2 = np.array([[1.0, 0.0]])


def test_control_design_place_lqr_observer(app):
    s = Session(bg_motor())
    cd = ControlDesignDialog(s)
    assert cd.set_matrices(A2, B2, C2, [[0]], ["pos", "vel"])
    assert cd.ctrb_rank == 2 and cd.obsv_rank == 2
    K = cd.do_place([-2 + 1j, -2 - 1j])
    E = np.linalg.eigvals(A2 - B2 @ K)
    np.testing.assert_allclose(sorted(E, key=lambda z: z.imag), [-2 - 1j, -2 + 1j], atol=1e-8)
    # repeated poles fall back to Ackermann (SISO)
    K = cd.do_place([-3, -3])
    np.testing.assert_allclose(np.linalg.eigvals(A2 - B2 @ K), [-3, -3], atol=1e-5)
    # LQR with Bryson's rule
    Q, Rm = cd.set_bryson([0.1, 1.0], [2.0])
    np.testing.assert_allclose(np.diag(Q), [100, 1])
    np.testing.assert_allclose(Rm, [[0.25]])
    K, P, E = cd.do_lqr()
    Kref, Pref, Eref = L.lqr(A2, B2, Q, Rm)
    np.testing.assert_allclose(K, Kref)
    assert np.all(np.real(E) < 0)
    # observer: 5x faster than the LQR poles
    Lg = cd.do_observer()
    Eo = np.linalg.eigvals(A2 - Lg @ C2)
    np.testing.assert_allclose(sorted(Eo.real), sorted(5 * np.real(np.linalg.eigvals(A2 - B2 @ K))), rtol=1e-2)
    # explicit observer poles
    Lg = cd.do_observer([-20, -21])
    np.testing.assert_allclose(sorted(np.linalg.eigvals(A2 - Lg @ C2).real), [-21, -20], atol=1e-8)
    # preview with observer runs and converges
    cd.p_obs.setChecked(True)
    t, x, u, label, disc = cd.preview_data()
    assert "observer" in label and np.abs(x[:, -1]).max() < 1e-3
    cd.close()


def test_control_design_discrete_and_insert(app):
    s = Session(bg_motor())
    cd = ControlDesignDialog(s)
    cd.set_matrices(A2, B2, C2)
    cd.do_lqr()
    cd.d_ts.setText("0.0005")
    Kd, E = cd.do_discrete()
    assert np.all(np.abs(E) < 1)
    sysd = cd.sysd
    assert abs(sysd.dt - 0.0005) < 1e-15
    Kref, _P, _E = L.dlqr(np.asarray(sysd.A), np.asarray(sysd.B), np.eye(2), np.eye(1))
    np.testing.assert_allclose(Kd, Kref)
    # discrete pole placement from s-plane poles
    cd.d_method.setCurrentIndex(1)
    cd.d_poles.setText("-4, -5")
    Kd, E = cd.do_discrete()
    np.testing.assert_allclose(sorted(np.abs(E)), sorted(np.exp(np.array([-5, -4]) * 0.0005)), rtol=1e-6)
    t, x, u, label, disc = cd.preview_data()
    assert disc
    # insert -K and observer, model still compiles
    cd.do_place([-4, -5])
    comp = cd.insert_gain()
    Kins = parse_matrix(comp.params["K"])
    np.testing.assert_allclose(Kins, -cd.K, rtol=1e-9)
    cd.do_observer([-20, -21])
    obs = cd.insert_observer()
    assert obs.type == "StateSpace"
    feed_inputs(s.project, comp)
    feed_inputs(s.project, obs)
    compile_project(s.project)
    cd.close()


def test_control_design_from_linear_model_and_paste(app):
    s = Session(bg_motor())
    lm = L.linearize(compile_project(bg_motor()), ["Se.effort"], ["w.flow"])
    cd = ControlDesignDialog(s, linear_model=lm)
    np.testing.assert_allclose(cd.A, lm.A)
    assert cd.states == lm.states
    assert cd.paste_matlab("A = [0 1; -2 -3];\nB = [0; 1];\nC = [1 0];\nD = 0;")
    np.testing.assert_allclose(cd.A, [[0, 1], [-2, -3]])
    K = cd.do_place([-5, -6])
    np.testing.assert_allclose(sorted(np.linalg.eigvals(cd.A - cd.B @ K).real), [-6, -5], atol=1e-8)
    assert "place(A, B, p)" in cd.matlab_code()
    cd.close()


# ----------------------------------------------------------------------------- discretize


def test_discretize_forward_euler(app):
    d = DiscretizeDialog(None, "[1]", "[1 1]")
    d.set_sample_time(0.1)
    d.set_method("euler")
    r = d.result()
    assert r == {"num": "[0.1]", "den": "[1 -0.9]", "ts": 0.1, "method": "euler"}
    # default 2000 Hz and accept path
    d2 = DiscretizeDialog(None, "[1]", "[1 1]")
    assert abs(d2.sample_time() - 0.0005) < 1e-15
    d2.set_method("tustin")
    d2.accept()
    assert d2.result()["method"] == "tustin"
    d3 = DiscretizeDialog(None, "[1 2 3]", "[1 1]")    # improper
    assert d3.result() is None


@pytest.mark.skipif(mlab.find_matlab() is None or not os.environ.get("BONDSIM_MATLAB_TESTS"),
                    reason="MATLAB test (set BONDSIM_MATLAB_TESTS=1)")
def test_matlab_script_runs(motor_dialog):
    """Slow (MATLAB start-up 10-30 s): opt in with BONDSIM_MATLAB_TESTS=1."""
    _s, dlg = motor_dialog
    rc, out = mlab.run_script(dlg.matlab_code() + "disp(pole(G));\n")
    assert rc == 0, out
    assert "-10" in out and "-3.5" in out
