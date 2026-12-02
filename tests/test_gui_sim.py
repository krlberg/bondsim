"""GUI tests for the simulator window, plotting, sweep, fitting and animation."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import time  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from helpers import build  # noqa: E402
from bondsim.core import model as mdl  # noqa: E402
from bondsim.core.compiler import compile_project  # noqa: E402
from bondsim.core.simulator import simulate  # noqa: E402
from bondsim.gui.session import Session  # noqa: E402

app = QApplication.instance() or QApplication([])

from bondsim.gui import plotting  # noqa: E402
from bondsim.gui.animation import AnimationWindow  # noqa: E402
from bondsim.gui.simwindow import (  # noqa: E402
    ImportDataDialog, RunPropertiesDialog, SimulatorWindow, SweepDialog, group_path,
)


def dc_motor(R=2.0, t_end=1.0):
    p = build({"V": ("VoltageSource", {"V": 12}), "R": ("Resistor", {"R": R}), "L": ("Inductor", {"L": 0.01}),
               "M": ("DCMotor", {"k": 0.05}), "G": ("Ground", {}), "J": ("Inertia", {"J": 1e-4}),
               "b": ("RotationalDamper", {"d": 1e-4}), "phi": ("RotPositionSensor", {})},
              [("V.p", "R.p"), ("R.n", "L.p"), ("L.n", "M.p"), ("M.n", "G.p"), ("V.n", "G.p"),
               ("M.shaft", "J.a"), ("J.b", "b.a"), ("J.b", "phi.a")])
    p.settings = {"t_end": t_end}
    return p


def cart_pendulum():
    g, M, m, l = 9.81, 1.0, 0.2, 0.5
    p = build({
        "Jx": ("One", {}), "Mc": ("I", {"i": M}), "xc": ("Dq", {}),
        "Jw": ("One", {}), "th": ("Dq", {"q_initial": 0.3}), "Jr": ("I", {"i": 0.01}),
        "Jvx": ("One", {}), "mx": ("I", {"i": m}), "Zx": ("Zero", {}),
        "Jvy": ("One", {}), "my": ("I", {"i": m}), "gy": ("Se", {"effort": -m * g}),
        "Tx": ("MTF", {}), "Ty": ("MTF", {}),
        "cx": ("Expression", {"expression": f"{l}*cos(input1)"}),
        "sy": ("Expression", {"expression": f"-{l}*sin(input1)"}),
    }, [
        ("Jx.p", "Mc.p"), ("Jx.p", "xc.p"), ("Jw.p", "th.p"), ("Jw.p", "Jr.p"),
        ("Jx.p", "Zx.p"), ("Jw.p", "Tx.p1"), ("Tx.p2", "Zx.p"), ("Zx.p", "Jvx.p"), ("Jvx.p", "mx.p"),
        ("Jw.p", "Ty.p1"), ("Ty.p2", "Jvy.p"), ("Jvy.p", "my.p"), ("gy.p", "Jvy.p"),
        ("th.q", "cx.input1"), ("th.q", "sy.input1"), ("cx.output", "Tx.r"), ("sy.output", "Ty.r"),
    ])
    p.settings = {"t_end": 3.0}
    return p


def wait_for(cond, timeout=60.0):
    t0 = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.005)
        if time.time() - t0 > timeout:
            raise AssertionError("timed out")
    app.processEvents()


@pytest.fixture
def win():
    s = Session(dc_motor())
    w = SimulatorWindow(s)
    w.show()
    app.processEvents()
    yield w
    w.close()
    w.deleteLater()
    app.processEvents()


def run_and_wait(w):
    w.run()
    assert w.is_running()
    wait_for(lambda: not w.is_running())


def test_run_and_plot(win):
    w = win
    w.plots.set_variables(0, ["M.omega"])
    w.plots.add_plot()
    w.plots.set_variables(1, ["M.i", "L.u"])
    run_and_wait(w)
    assert len(w.session.results) == 1
    assert w.plots.line_count(0) == 1 and w.plots.line_count(1) == 2
    xd = w.plots.axes[0].get_lines()[0].get_xdata()
    assert xd[-1] == pytest.approx(1.0)
    # both time plots share their x axis
    assert w.plots.axes[0].get_shared_x_axes().joined(w.plots.axes[0], w.plots.axes[1])
    # the browser shows grouped, checkable variables of the model
    assert "M.omega" in w.browser._leaves
    assert "Elapsed" in w.elapsed_label.text()


def test_variable_browser_toggle_and_filter(win):
    w = win
    w.refresh_model()
    it = w.browser._leaves["M.omega"]
    it.setCheckState(0, plotting.Qt.Checked)
    assert w.plots.current()["ys"] == ["M.omega"]
    w.browser.filter.setText("omega")
    assert not it.isHidden() and w.browser._leaves["R.u"].isHidden()
    assert group_path("e:GY.p1", {("GY",), ("GY", "p1")}) == (("GY", "p1"), "e:GY.p1")
    assert group_path("Motor.L.i") == (("Motor", "L"), "i")
    assert group_path("omega[J.b]") == (("J",), "omega[J.b]")


def test_x_variable_switching(win):
    w = win
    w.plots.set_variables(0, ["M.i"])
    run_and_wait(w)
    w.plots.set_x("M.omega")
    ln = w.plots.axes[0].get_lines()[0]
    r = w.session.last_result
    np.testing.assert_allclose(ln.get_xdata(), r["M.omega"])
    assert w.plots.axes[0].get_xlabel() == "M.omega"
    # browser follows the selected plot
    assert w.browser.xcombo.currentText() == "M.omega"
    w.plots.set_x(plotting.TIME)
    np.testing.assert_allclose(w.plots.axes[0].get_lines()[0].get_xdata(), r.t)


def test_keep_runs_overlay(win):
    w = win
    w.plots.set_variables(0, ["M.omega"])
    run_and_wait(w)
    w.act_keep.setChecked(True)
    w.session.set_parameter("R.R", "4")
    run_and_wait(w)
    assert len(w.session.results) == 2
    labels = w.plots.line_labels(0)
    assert len(labels) == 2 and any("run 1" in s for s in labels) and any("run 2" in s for s in labels)
    lines = w.plots.axes[0].get_lines()
    assert lines[1].get_linewidth() > lines[0].get_linewidth()      # newest is thicker
    w.act_keep.setChecked(False)
    run_and_wait(w)
    assert len(w.session.results) == 1 and w.plots.line_count(0) == 1


def test_sweep_three_values(win):
    w = win
    w.plots.set_variables(0, ["M.omega"])
    w.start_sweep("R.R", [1.0, 2.0, 4.0])
    wait_for(lambda: not w.is_running())
    assert [r.label for r in w.session.results] == ["R.R = 1", "R.R = 2", "R.R = 4"]
    assert w.plots.line_count(0) == 3
    finals = [r["M.omega"][-1] for r in w.session.results]
    assert finals[0] > finals[1] > finals[2]
    # the dialog produces linear and log ranges
    dlg = SweepDialog(w.session.parameter_list(), w)
    dlg.param.setCurrentIndex(dlg.param.findData("R.R"))
    dlg.start.setValue(1)
    dlg.stop.setValue(100)
    dlg.count.setValue(3)
    dlg.log.setChecked(True)
    np.testing.assert_allclose(dlg.sweep_values(), [1, 10, 100])
    dlg.rb_list.setChecked(True)
    dlg.values_edit.setText("1, 2.5; 7")
    assert dlg.sweep_values() == [1, 2.5, 7]


def test_stop_cancels(win):
    w = win
    w.session.set_settings({"t_end": 200.0, "method": "rk4", "step": 1e-4, "output_points": 2001})
    w.run()
    wait_for(lambda: w.progress.value() > 0 or not w.is_running(), 20)
    w.stop()
    wait_for(lambda: not w.is_running(), 20)
    assert len(w.session.results) == 0


def test_curve_fitting_recovers_parameter(win, tmp_path):
    w = win
    # synthetic "measurement" generated with R = 2.0
    cm = compile_project(dc_motor(R=2.0))
    r = simulate(cm, {"t_end": 0.5, "output_points": 201})
    rng = np.random.default_rng(1)
    y = r["M.omega"] + rng.normal(0, 0.002 * np.ptp(r["M.omega"]), len(r.t))
    w.session.add_measured("omega_meas", r.t, y, "synthetic")
    w.session.set_parameter("R.R", "2.6")
    dlg = w.curve_fitting()
    dlg.set_measured("omega_meas")
    dlg.set_target("M.omega")
    dlg.set_param("R.R", fit=True, initial=2.6, lower=0.2, upper=20)
    dlg.max_nfev.setValue(60)
    dlg.start_fit()
    assert dlg.is_running()
    wait_for(lambda: not dlg.is_running(), 120)
    assert dlg.fit_result is not None, dlg.result_text.text()
    R_fit = dlg.fit_result.values["R.R"]
    assert abs(R_fit - 2.0) / 2.0 < 0.02
    assert "RMS" in dlg.result_text.text()
    assert len(dlg.figure.axes[0].get_lines()) == 3        # measured, initial, fitted
    dlg.grab().save(str(tmp_path / "fit.png"))
    dlg.apply_to_model()
    comp, _ = mdl.find_path(w.session.project, "R")
    assert abs(float(comp.params["R"]) - R_fit) < 1e-4 * R_fit
    dlg.show_in_simulator()
    assert w.session.last_result is dlg.fit_result.result
    assert "meas:omega_meas" in w.plots.current()["ys"]
    dlg.close()


def test_export_csv_and_figures(win, tmp_path):
    w = win
    w.plots.set_variables(0, ["M.omega", "M.i"])
    run_and_wait(w)
    path = w.export_csv(str(tmp_path / "out.csv"))
    with open(path) as fh:
        header = fh.readline().strip()
    assert header == "time,M.omega,M.i"
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    assert data.shape == (len(w.session.last_result.t), 3)
    w.export_csv(str(tmp_path / "sel.csv"), ["L.u"])
    for ext in ("png", "svg", "pdf"):
        p = w.export_figure(str(tmp_path / f"fig.{ext}"), 20, 10, 100, 12)
        assert os.path.getsize(p) > 1000
    from matplotlib.image import imread
    img = imread(str(tmp_path / "fig.png"))
    assert img.shape[1] == pytest.approx(20 / 2.54 * 100, abs=2)


def test_plot_setup_persistence(tmp_path):
    s = Session(dc_motor())
    w = SimulatorWindow(s)
    w.plots.set_variables(0, ["M.omega"])
    w.plots.add_plot()
    w.plots.set_variables(1, ["M.i"])
    w.plots.set_x("M.omega")
    w.plots.update_spec(1, {"title": "Current vs speed"})
    assert s.project.plots[1]["x"] == "M.omega" and s.project.plots[1]["title"] == "Current vs speed"
    path = str(tmp_path / "motor.bsim")
    s.save(path)
    w.close()
    s2 = Session(mdl.Project.load(path))
    w2 = SimulatorWindow(s2)
    assert [p["ys"] for p in w2.plots.specs] == [["M.omega"], ["M.i"]]
    assert w2.plots.specs[1]["x"] == "M.omega" and w2.plots.specs[1]["title"] == "Current vs speed"
    # projectReplaced reloads the setup
    s2.replace_project(dc_motor())
    assert [p["ys"] for p in w2.plots.specs] == [[]]
    w2.close()


def test_import_measured_and_plot(win, tmp_path):
    w = win
    f = tmp_path / "meas.csv"
    t = np.linspace(0, 1, 51)
    np.savetxt(f, np.column_stack([t, 2 * t, t ** 2]), delimiter=",", header="time,speed,current", comments="")
    dlg = ImportDataDialog(w.session, str(f), w)
    assert dlg.time_col.currentIndex() == 0 and dlg.preview.rowCount() == 51
    dlg.set_columns(0, [1, 2], ["speed_m", "current_m"])
    dlg.t_offset.setValue(0.5)
    dlg.accept_import()
    assert [m["name"] for m in w.session.measured] == ["speed_m", "current_m"]
    np.testing.assert_allclose(w.session.measured[0]["t"], t + 0.5)
    assert "meas:speed_m" in w.browser._leaves
    w.plots.set_variables(0, ["meas:speed_m"])
    assert w.plots.line_labels(0) == ["speed_m (measured)"]


def test_compile_error_does_not_crash():
    p = build({"V": ("VoltageSource", {}), "R": ("Resistor", {})}, [("V.p", "R.p"), ("V.n", "R.n")])
    s = Session(p)
    w = SimulatorWindow(s)
    w.show()
    w.run()
    app.processEvents()
    assert not w.is_running()
    assert "Ground" in w._last_error
    assert "Model error" in w.statusBar().currentMessage()
    w.close()


def test_run_properties_dialog():
    s = Session(dc_motor())
    dlg = RunPropertiesDialog(s.settings(), True)
    dlg.method.setCurrentIndex(dlg.method.findData("rk4"))
    assert dlg.step.isEnabled() and not dlg.rtol.isEnabled()
    dlg.freq.setText("1000")
    dlg.freq.textEdited.emit("1000")
    assert dlg.ts.value() == pytest.approx(1e-3)
    dlg.t_end.setValue(2.5)
    v = dlg.values()
    s.set_settings(v)
    assert s.settings()["method"] == "rk4" and s.settings()["discrete_ts"] == pytest.approx(1e-3)
    assert s.settings()["t_end"] == 2.5


def test_data_cursor(win):
    w = win
    w.plots.set_variables(0, ["M.omega", "M.i"])
    run_and_wait(w)
    w.plots.set_cursor(0.5, 0)
    vals = w.plots.cursor_values(0)
    assert vals["M.omega"] == pytest.approx(w.session.last_result.at("M.omega", 0.5), rel=1e-6)
    assert set(vals) == {"M.omega", "M.i"}
    w.plots.set_cursor(None)
    assert w.plots.cursor_values(0) == {}


def test_animation_renders_frames(tmp_path):
    s = Session(cart_pendulum())
    w = SimulatorWindow(s)
    run_and_wait(w)
    a = AnimationWindow(s)
    a.show()
    a.set_settings(template="cart", cart={"x": "xc.q", "angle": "th.q", "length": 0.5, "width": 0.3,
                                          "zero": "upright", "positive": "clockwise"})
    assert s.project.animation["cart"]["x"] == "xc.q"
    imgs = []
    for t in (0.0, 1.0, 2.0):
        a.set_time(t)
        img = a.canvas.grab().toImage()
        imgs.append(img)
    assert a.canvas.frames >= 3
    assert imgs[0] != imgs[1]
    # wheel template
    a.set_settings(template="wheel", wheel={"angle": "th.q"})
    a.set_time(0.5)
    a.canvas.grab().save(str(tmp_path / "wheel.png"))
    # playback advances time and loops
    a.speed.setCurrentIndex(a.speed.findData(4.0))
    a.set_time(2.9)
    a.play()
    wait_for(lambda: a.t < 2.9 or not a.playing, 5)
    assert a.t < 2.9 and a.playing        # looped back to the start
    a.pause()
    a.close()
    # settings persist through the project
    a2 = AnimationWindow(s)
    assert a2.settings["template"] == "wheel" and a2.settings["cart"]["x"] == "xc.q"
    a2.close()
    w.close()
