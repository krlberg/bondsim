"""Editing parameters that are declared inside equation code (equation blocks, imported 20-sim
models) from the simulation window's parameter table must stick and be used by the simulation."""
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from helpers import build
from bondsim.core import model as m

CODE = """parameters
    tau = 0.5;   // time constant
initialvalues
    x = 0;
equations
    ddt(x) = (input - x)/tau;
    output = x;"""

SIDOPS = """parameters
real k = 0.01 {N.m/A};\t\t// motor constant
real global hidden L = 1e-3 {H};
variables
real y;
equations
y = k;"""


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_set_code_parameter():
    assert "real k = 0.6 {N.m/A};\t\t// motor constant" in m.set_code_parameter(SIDOPS, "k", "0.6")
    assert "real global hidden L = 2e-3 {H};" in m.set_code_parameter(SIDOPS, "L", "2e-3")
    assert m.set_code_parameter(SIDOPS, "y", "1") is None          # not a parameter
    assert m.set_code_parameter(SIDOPS, "k", "2*L") is None         # expressions are not written into code
    assert "tau = 2;   // time constant" in m.set_code_parameter(CODE, "tau", "2")


def test_parameter_table_edit_sticks_and_reruns(app):
    from bondsim.gui.session import Session
    from bondsim.gui.simwindow import SimulatorWindow
    p = build({"s": ("Step", {}), "E": ("EquationBlock", {"code": CODE})}, [("s.output", "E.input")])
    s = Session(p)
    w = SimulatorWindow(s)
    w.refresh_model()
    tbl = w.params.table
    row = next(r for r in range(tbl.rowCount()) if tbl.item(r, 0).text() == "E.tau")
    for new, tau in (("2", 2.0), ("0.5*3", 1.5)):
        tbl.item(row, 1).setText(new)
        app.processEvents()
        w.refresh_model()
        row = next(r for r in range(tbl.rowCount()) if tbl.item(r, 0).text() == "E.tau")
        assert tbl.item(row, 1).text() == new
        s.set_settings({**s.settings(), "t_end": 1.0})
        w.run()
        assert w.wait(60000)
        y = s.last_result["E.output"][-1]
        assert abs(y - (1 - np.exp(-1 / tau))) < 1e-4
    w.close()
