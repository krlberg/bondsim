"""GUI: LaTeX equations dialog, symbolic TF tab, causal strokes on bonds."""
import os
import time

import pytest
from PySide6.QtWidgets import QApplication

from bondsim.core import model as m
from bondsim.core.compiler import compile_project
from bondsim.selftest import _motor

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_equations_dialog_latex(app):
    from bondsim.gui.dialogs import EquationsDialog
    d = EquationsDialog(compile_project(_motor()))
    src = d.latex.latex()
    assert src.startswith("\\begin{align*}") and "\\dot{p}_{L}" in src
    assert d.latex.b_copy.isEnabled()
    d.latex.copy()
    assert QApplication.clipboard().text() == src
    d.latex.legend_box.setChecked(True)
    assert d.latex.latex().startswith("% $")
    d.latex.copy_document()
    assert "\\documentclass" in QApplication.clipboard().text()
    assert "bmatrix" in d.ss.latex()
    d.close()


def test_equations_dialog_discrete_model_shows_message(app):
    from bondsim.gui.dialogs import EquationsDialog
    cm = compile_project(m.Project.load(os.path.join(EXAMPLES, "04 Discrete controller (sample and hold).bsim")))
    d = EquationsDialog(cm)
    assert d.latex.latex() == "" and not d.latex.b_copy.isEnabled()
    d.close()


def test_symbolic_tf_tab(app):
    from bondsim.gui.linwindow import LinearizationDialog
    from bondsim.gui.session import Session
    s = Session(_motor())
    dlg = LinearizationDialog(s)
    dlg.set_inputs(["Se.effort"])
    dlg.set_outputs(["w.flow"])
    assert dlg.linearize() is not None
    dlg.tabs.setCurrentWidget(dlg.sym_view)
    t0 = time.time()
    while not dlg.sym_view.latex() and time.time() - t0 < 30:
        app.processEvents()
        time.sleep(0.01)
    src = dlg.sym_view.latex()
    assert "\\frac{w(s)}{S_{e}(s)}" in src and "\\begin{equation}" in src
    dlg.close()


def test_bonds_show_causal_strokes(app):
    from bondsim.gui.mainwindow import MainWindow
    w = MainWindow()
    w.open_file(os.path.join(EXAMPLES, "02 Mass-spring-damper (bond graph).bsim"))
    w.editor.update_causality()
    bonds = [it for it in w.editor.scene.conn_items.values() if it.kind == "bond"]
    assert bonds and all(it.stroke in ("src", "dst") for it in bonds)
    assert all(not it._stroke.isEmpty() for it in bonds)
    w.session.dirty = False if hasattr(w.session, "dirty") else None
    w.close()
