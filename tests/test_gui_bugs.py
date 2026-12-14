"""Regression tests for GUI bugs found by driving every window like a user would."""
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("BONDSIM_SETTINGS", os.path.join(tempfile.mkdtemp(), "bondsim-test.ini"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QPushButton  # noqa: E402

from test_core import bg_motor  # noqa: E402
from test_gui_sim import dc_motor, wait_for  # noqa: E402
from bondsim.gui.session import Session  # noqa: E402

app = QApplication.instance() or QApplication([])


def button(widget, text):
    return next(b for b in widget.findChildren(QPushButton) if b.text() == text)


@pytest.fixture
def no_boxes(monkeypatch):
    """Record (instead of showing) modal message boxes."""
    shown = []
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: shown.append(a) or QMessageBox.Ok))
    return shown


# ----------------------------------------------------------------------------- control design buttons

def test_control_design_buttons_do_not_receive_clicked_bool(monkeypatch):
    """QPushButton.clicked(bool) used to arrive as `poles=False` / `text=False`."""
    from bondsim.gui.linwindow import ControlDesignDialog
    cd = ControlDesignDialog(Session(bg_motor()))
    cd.set_matrices(np.array([[0.0, 1.0], [2.0, -1.0]]), np.array([[0.0], [1.0]]), np.array([[1.0, 0.0]]))
    cd.pp_poles.setText("-2, -3")
    button(cd, "Compute K").click()
    assert cd.pp_poles.text() == "-2, -3"
    assert cd.K is not None
    np.testing.assert_allclose(sorted(np.linalg.eigvals(cd.A - cd.B @ cd.K).real), [-3, -2], atol=1e-8)
    cd.ob_faster.setChecked(True)
    button(cd, "Compute L").click()
    assert cd.ob_faster.isChecked() and cd.L is not None
    QApplication.clipboard().setText("A = [0 1; -2 -3];\nB = [0; 1];\nC = [1 0];")
    button(cd, "Paste from MATLAB").click()
    np.testing.assert_allclose(cd.A, [[0, 1], [-2, -3]])
    cd.close()


def test_paste_matlab_with_bad_matrix_reports_error():
    from bondsim.gui.linwindow import ControlDesignDialog
    cd = ControlDesignDialog(Session(bg_motor()))
    assert cd.paste_matlab("A = [1 2; 3];\nB = [0; 1];") is False
    assert "Cannot read A" in cd.status.text()
    cd.close()


def test_discretize_sample_frequency_never_zero():
    """The 1e-6 Hz minimum was rounded to 0 by the 4-decimal spin box: entering 0 Hz
    raised ZeroDivisionError."""
    from bondsim.gui.linwindow import DiscretizeDialog
    d = DiscretizeDialog(None, "[1]", "[1 1]")
    assert d.freq.minimum() > 0
    d.freq.setValue(0.0)
    assert d.freq.value() > 0 and d.sample_time() > 0
    d._freq_changed(0.0)
    d.ts.setText("abc")
    assert d.sample_time() > 0
    d.close()


def test_infinite_loop_gain_is_rejected():
    from bondsim.gui.linwindow import LinearizationDialog
    dlg = LinearizationDialog(Session(bg_motor()))
    dlg.set_inputs(["Se.effort"])
    dlg.set_outputs(["w.flow"])
    assert dlg.linearize() is not None
    dlg.set_gain(2.0)
    for text in ("inf", "1e400", "nan"):
        dlg.k_edit.setText(text)
        dlg._k_edited()
        assert dlg.k == 2.0 and dlg.k_edit.text() == "2"
    dlg.close()


def test_matlab_export_to_unwritable_path_is_reported(tmp_path):
    from bondsim.gui.linwindow import ControlDesignDialog, LinearizationDialog
    bad = str(tmp_path / "missing" / "x.m")
    dlg = LinearizationDialog(Session(bg_motor()))
    dlg.set_inputs(["Se.effort"])
    dlg.set_outputs(["w.flow"])
    dlg.linearize()
    assert dlg.export_matlab(bad) is None and "Could not save" in dlg.status.text()
    dlg.close()
    cd = ControlDesignDialog(Session(bg_motor()))
    cd.set_matrices(np.array([[0.0, 1.0], [2.0, -1.0]]), np.array([[0.0], [1.0]]), np.array([[1.0, 0.0]]))
    assert cd.export_matlab(bad) is None and "Could not save" in cd.status.text()
    cd.close()


# ----------------------------------------------------------------------------- simulator exports

@pytest.fixture
def simwin():
    from bondsim.gui.simwindow import SimulatorWindow
    w = SimulatorWindow(Session(dc_motor()))
    w.show()
    app.processEvents()
    yield w
    w.close()
    app.processEvents()


def test_export_figure_dialog_validates_size(simwin):
    from bondsim.gui.simwindow import ExportFigureDialog
    dlg = ExportFigureDialog(parent=simwin)
    dlg.preset.setCurrentText("Custom")
    for w, h, msg in (("0", "10", "width"), ("", "10", "width"), ("10", "-1", "height"),
                      ("0.1", "0.1", "pixels"), ("2000", "10", "pixels")):
        dlg.w.setText(w)
        dlg.h.setText(h)
        dlg._accept()
        assert dlg.result() == 0 and msg in dlg.error.text()
    dlg.w.setText("20")
    dlg.h.setText("10")
    dlg._accept()
    assert dlg.result() == 1 and dlg.error.text() == ""


def test_export_errors_are_reported_not_raised(simwin, monkeypatch, tmp_path):
    from bondsim.gui import simwindow as S
    w = simwin
    w.plots.set_variables(0, ["M.omega"])
    w.run()
    wait_for(lambda: not w.is_running())
    shown = []
    monkeypatch.setattr(S, "_message", lambda parent, title, text, *a: shown.append((title, text)))
    monkeypatch.setattr(S.QDialog, "exec", lambda self: S.QDialog.Accepted)
    bad = str(tmp_path / "missing" / "dir" / "out")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (bad + ".csv", "")))
    w.export_data()
    assert shown and shown[-1][0] == "Export Data"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (bad + ".png", "")))
    w.export_figure_dialog()
    assert shown[-1][0] == "Export Figure"


# ----------------------------------------------------------------------------- code export

def test_code_export_saves_current_settings_not_stale_result(tmp_path, monkeypatch):
    from bondsim.gui.codeexport import CodeExportDialog
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(tmp_path)))
    s = Session(bg_motor())
    d = CodeExportDialog(s)
    d.name.setText("first")
    assert d.generate()
    d.name.setText("second")
    d.save()
    assert sorted(os.listdir(tmp_path)) == ["second"]
    # a model edit also invalidates the generated code
    d.generate()
    s.set_parameter("Se.effort", "3")
    assert d._result is None
    d.close()


def test_code_export_unwritable_folder_is_reported(tmp_path, monkeypatch, no_boxes):
    from bondsim.gui.codeexport import CodeExportDialog
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(blocker)))
    d = CodeExportDialog(Session(bg_motor()))
    d.save()
    assert no_boxes and "could not save" in d.log.toPlainText()
    d.close()


# ----------------------------------------------------------------------------- parameters dialog

def test_parameters_dialog_keeps_rows_after_invalid_value():
    """A typo used to empty the whole table (the model no longer compiled), so it
    could not be corrected in the dialog."""
    from bondsim.gui.dialogs import ParametersDialog
    s = Session(dc_motor())
    pd = ParametersDialog(s)
    keys = [pd.table.item(r, 0).text() for r in range(pd.table.rowCount())]
    n = len(keys)
    r = keys.index("R.R")
    pd.table.item(r, 1).setText("2*")
    assert pd.table.rowCount() == n
    assert "does not compile" in pd.status.text()
    pd.table.item(r, 1).setText("3")
    assert pd.table.rowCount() == n and "does not compile" not in pd.status.text()
    assert s.project.main.by_name("R").params["R"] == "3"
    # an emptied cell restores the value instead of storing ""
    r = [pd.table.item(i, 0).text() for i in range(pd.table.rowCount())].index("R.R")
    pd.table.item(r, 1).setText("")
    assert pd.table.item(r, 1).text() == "3" and s.project.main.by_name("R").params["R"] == "3"
    pd.close()


# ----------------------------------------------------------------------------- diagram view

def test_fit_with_collapsed_view_keeps_a_usable_zoom(tmp_path):
    """Fit on a zero-size view (docks dragged over the diagram) set the scale to 0:
    the diagram vanished and the next zoom raised ZeroDivisionError."""
    from PySide6.QtCore import QSettings
    from bondsim.gui.mainwindow import MainWindow
    w = MainWindow(Session(bg_motor()))
    w.settings = QSettings(str(tmp_path / "own.ini"), QSettings.IniFormat)   # keep the odd geometry private
    w.show()
    app.processEvents()
    view = w.editor.view
    view.setFixedSize(0, 0)
    app.processEvents()
    view.fit()
    assert view.zoom() > 0
    w.a_zoom_in.trigger()
    assert view.zoom() > 0
    view.setTransform(view.transform().scale(0, 0))     # degenerate transform from elsewhere
    view.zoom_by(1.25)
    assert view.zoom() >= 0.1
    w.session.dirty = False
    w.close()


def test_fit_and_code_export_open_when_compiler_fails_unexpectedly(monkeypatch):
    """Curve Fit only caught CompileError: any other compiler exception (e.g. a quoted
    parameter value "'q'" gives AttributeError) stopped the dialog from opening."""
    from bondsim.gui import codeexport
    from bondsim.gui import session as session_mod
    from bondsim.gui.codeexport import CodeExportDialog
    from bondsim.gui.simwindow import FitDialog

    def boom(*a, **k):
        raise AttributeError("'str' object has no attribute 'free_symbols'")
    monkeypatch.setattr(session_mod, "compile_project", boom)
    monkeypatch.setattr(codeexport, "export_c", boom)
    s = Session(dc_motor())
    fd = FitDialog(s)
    assert "errors" in fd.result_text.text()
    fd.start_fit()
    assert "Cannot fit" in fd.result_text.text() and not fd.is_running()
    fd.close()
    cd = CodeExportDialog(s)
    assert "free_symbols" in cd.log.toPlainText()
    assert cd.generate() is False
    cd.close()


def test_submodel_parameter_rename_to_existing_name_is_rejected(mainwin):
    """Renaming row 'p2' to 'p1' in the submodel parameter table merged the rows and
    silently dropped a parameter."""
    from bondsim.core import model as mdl
    w = mainwin
    ed = w.editor
    sub = ed.add_component(mdl.SUBMODEL, (0, 300), "S")
    ed.set_submodel_params(sub, [{"name": "p1", "value": "1"}, {"name": "p2", "value": "2"}])
    ed.select_ids([sub.id])
    w.properties.rebuild()
    msgs = []
    ed.statusMessage.connect(msgs.append)
    tbl = w.properties.sub_table
    tbl.item(1, 0).setText("p1")
    assert sub.params == {"p1": "1", "p2": "2"} and "defined twice" in msgs[-1]
    w.properties._add_sub_param(sub.id)          # nor via Add with the conflicting row in the table
    assert sub.params == {"p1": "1", "p2": "2"}
    tbl.item(1, 0).setText("k")
    assert sub.params == {"p1": "1", "k": "2"}


def test_huge_input_count_typo_does_not_hang_the_editor(mainwin):
    """'inputs' = 999999999999 on a Product block built 10^12 ports (memory exhaustion)."""
    import time
    w = mainwin
    ed = w.editor
    c = ed.add_component("Product", (0, 300), "prod")
    ed.select_ids([c.id])
    app.processEvents()
    for text in ("999999999999", "1e400", "inf"):
        edit = w.properties.param_editors["inputs"]
        t0 = time.time()
        edit.setText(text)
        edit.editingFinished.emit()
        app.processEvents()
        assert time.time() - t0 < 5
        assert len(ed.scene.comp_items[c.id].g.ports) <= 65
    assert not w.check_model()          # reported as a model error, not a crash


# ----------------------------------------------------------------------------- undo and edits from other windows

@pytest.fixture
def mainwin(tmp_path):
    from PySide6.QtCore import QSettings
    from bondsim.gui.mainwindow import MainWindow
    w = MainWindow(Session(dc_motor()))
    w.settings = QSettings(str(tmp_path / "own.ini"), QSettings.IniFormat)
    w.show()
    app.processEvents()
    yield w
    w.session.dirty = False
    w.close()


def _move(ed, name, dx):
    comp = ed.current_diagram().by_name(name)
    it = ed.scene.comp_items[comp.id]
    it.setPos(it.pos().x() + dx, it.pos().y())
    ed.commit_moves()


def test_undo_does_not_silently_revert_simulator_edits(mainwin):
    """Parameters / run settings changed in the simulator (or by 'Apply to Model' of the fit)
    were not undo steps: undoing an earlier diagram edit reverted them without notice."""
    w = mainwin
    ed, s = w.editor, w.session
    _move(ed, "J", 40)
    s.set_parameter("R.R", "5")
    s.set_settings({"t_end": 3.0})
    s.project.plots = [{"x": "time", "ys": ["M.omega"]}]      # simulator plot setup (view state)
    ed.undo()               # undoes the run settings only
    assert s.settings()["t_end"] == 1.0 and s.project.main.by_name("R").params["R"] == "5"
    ed.undo()               # the parameter
    assert s.project.main.by_name("R").params["R"] == "2.0"
    assert s.project.main.by_name("J").pos == (440, 0)
    ed.undo()               # the move
    assert s.project.main.by_name("J").pos == (400, 0)
    assert s.project.plots == [{"x": "time", "ys": ["M.omega"]}]
    ed.redo()
    ed.redo()
    assert s.project.main.by_name("R").params["R"] == "5"


def test_plot_setup_change_shows_modified_marker(mainwin, tmp_path):
    """Changing the plots set session.dirty without updating the title, so the window
    looked saved and closing it still asked to save."""
    w = mainwin
    assert w.save_as(str(tmp_path / "m.bsim")) and not w.isWindowModified()
    sim = w.start_simulator()
    sim.wait()
    assert not w.isWindowModified()
    sim.plots.add_plot()
    assert w.session.dirty and w.isWindowModified()
    sim.close()


def test_insert_from_linearization_is_one_undo_step(mainwin):
    from bondsim.gui.linwindow import LinearizationDialog
    w = mainwin
    ed, s = w.editor, w.session
    _move(ed, "J", 40)
    n = len(s.project.main.components)
    d = LinearizationDialog(s)
    d.set_inputs(d.in_list.names()[:1])
    d.set_outputs(["M.omega"])
    assert d.linearize() is not None
    d.insert_block()
    assert len(s.project.main.components) == n + 1
    ed.undo()
    assert len(s.project.main.components) == n
    assert s.project.main.by_name("J").pos == (440, 0)       # the earlier move is still there
    d.close()


# ----------------------------------------------------------------------------- 20-sim export

def test_export_20sim_menu_action(tmp_path, no_boxes):
    from bondsim.core.emx import import_emx
    from bondsim.gui.mainwindow import MainWindow
    from PySide6.QtCore import QSettings
    w = MainWindow(Session(bg_motor()))
    w.settings = QSettings(str(tmp_path / "own.ini"), QSettings.IniFormat)   # keep its geometry private
    assert w.a_export_emx.text() == "Export as 20-sim Model…"
    path = str(tmp_path / "motor")
    assert w.export_20sim(path)
    assert os.path.exists(path + ".emx") and not no_boxes     # no warnings for a plain bond graph
    p, _ = import_emx(path + ".emx")
    assert len(p.main.components) == len(w.session.project.main.components)
    w.session.dirty = False
    w.close()
