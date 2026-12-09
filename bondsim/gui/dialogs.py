"""Small dialogs of the editor: equations, parameters, globals, quick guide."""
from __future__ import annotations

import re

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFontDatabase, QGuiApplication
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QTableWidget,
                               QTableWidgetItem, QTextBrowser, QVBoxLayout)

from .keys import keys


def mono_font():
    f = QFontDatabase.systemFont(QFontDatabase.FixedFont)
    f.setPointSize(max(f.pointSize(), 12))
    return f


class TextDialog(QDialog):
    """Read-only monospace text with a Copy button."""

    def __init__(self, title: str, text: str, header: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(820, 640)
        lay = QVBoxLayout(self)
        if header:
            lab = QLabel(header)
            lab.setWordWrap(True)
            lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lay.addWidget(lab)
        self.text = QPlainTextEdit(text)
        self.text.setReadOnly(True)
        self.text.setFont(mono_font())
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        lay.addWidget(self.text, 1)
        bar = QHBoxLayout()
        copy = QPushButton("Copy All")
        copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.text.toPlainText()))
        bar.addWidget(copy)
        bar.addStretch(1)
        close = QPushButton("Close")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        bar.addWidget(close)
        lay.addLayout(bar)


class EquationsDialog(QDialog):
    """The model's equations: differential equations in LaTeX (preview + copyable
    source), the state-space form for linear models, and the full text listing."""

    def __init__(self, cm, parent=None):
        super().__init__(parent)
        from PySide6.QtWidgets import QTabWidget
        from .latexview import LatexView
        self.setWindowTitle("Model Equations")
        self.resize(900, 700)
        lay = QVBoxLayout(self)
        n_in = len(getattr(cm, "source_names", []))
        header = (f"<b>{len(cm.state_names)}</b> states, <b>{n_in}</b> inputs, "
                  f"<b>{len(cm.param_keys)}</b> parameters.")
        if getattr(cm, "demoted", None):
            header += f" {len(cm.demoted)} dependent storage element(s) were eliminated."
        lab = QLabel(header)
        lab.setWordWrap(True)
        lay.addWidget(lab)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)
        self.latex = LatexView()
        self.ss = LatexView()
        self.tabs.addTab(self.latex, "Differential equations (LaTeX)")
        self.tabs.addTab(self.ss, "State space (LaTeX)")
        try:
            text = cm.equations_text()
        except Exception as err:   # pragma: no cover - engine problem
            text = f"could not format the equations: {err}"
        self.text = QPlainTextEdit(text)
        self.text.setReadOnly(True)
        self.text.setFont(mono_font())
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.tabs.addTab(self.text, "All equations (text)")
        self._fill(cm)
        bar = QHBoxLayout()
        bar.addStretch(1)
        close = QPushButton("Close")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        bar.addWidget(close)
        lay.addLayout(bar)

    def _fill(self, cm):
        from ..core.latex import SymbolicError, SymbolicModel
        try:
            sm = SymbolicModel(cm)
            lines = sm.equation_lines()
            src = sm.equations_latex()
            legend = sm.legend_latex()
        except SymbolicError as err:
            self.latex.set_message(f"These equations cannot be written symbolically: {err}. "
                                   "See the text listing.")
            self.ss.set_message("No state-space form.")
            return
        except Exception as err:  # noqa: BLE001
            self.latex.set_message(f"Could not write the equations in LaTeX: {err}")
            self.ss.set_message("No state-space form.")
            return
        if not lines:
            self.latex.set_message("The model has no states (no differential equations).")
        else:
            self.latex.set_content(lines, src, legend)
        try:
            ss = sm.state_space_latex()
            items = [("heading", "ẋ = A x + B u")]
            items += [("matrix", n if len(n) > 1 else f"\\mathbf{{{n}}}" if n in "xuy" else n, rows)
                      for n, rows in sm.matrix_entries()]
            self.ss.set_content(items, ss, legend)
        except SymbolicError as err:
            self.ss.set_message(f"No symbolic state-space form: {err}.")
        except Exception as err:  # noqa: BLE001
            self.ss.set_message(f"No symbolic state-space form: {err}")


class ParametersDialog(QDialog):
    """All parameters of the compiled model; values are editable."""

    COLS = ["Parameter", "Value", "Unit", "Evaluated", "Description"]

    def __init__(self, session, before_edit=None, parent=None):
        super().__init__(parent)
        self.session = session
        self.before_edit = before_edit
        self.setWindowTitle("Parameters")
        self.resize(860, 560)
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter parameters…")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._filter)
        top.addWidget(self.filter, 1)
        lay.addLayout(top)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Interactive)
        hh.setStretchLastSection(True)
        self.table.setColumnWidth(1, 160)
        lay.addWidget(self.table, 1)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        bb.accepted.connect(self.accept)
        lay.addWidget(bb)
        self.table.itemChanged.connect(self._edited)
        self.reload()

    def reload(self):
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        try:
            rows = self.session.parameter_list()
        except Exception as err:
            self.status.setText(f"<span style='color:#c00'>The model does not compile: {err}</span>")
            rows = []
        else:
            self.status.setText("Edit a value and press Return. Expressions and global parameter names "
                                "are allowed.")
        self._texts = {r["key"]: str(r["text"]) for r in rows}
        for r in rows:
            i = self.table.rowCount()
            self.table.insertRow(i)
            vals = [r["key"], r["text"], r["unit"], f"{r['value']:.6g}", r["desc"]]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if c != 1:
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                else:
                    f = mono_font()
                    it.setFont(f)
                self.table.setItem(i, c, it)
        self.table.blockSignals(False)
        self._filter(self.filter.text())

    def _filter(self, text):
        t = text.strip().lower()
        for r in range(self.table.rowCount()):
            hay = " ".join(self.table.item(r, c).text().lower() for c in (0, 4))
            self.table.setRowHidden(r, bool(t) and t not in hay)

    def _edited(self, item):
        if item.column() != 1:
            return
        key = self.table.item(item.row(), 0).text()
        text = item.text().strip()
        old = self._texts.get(key)
        if not text or text == old:
            if old is not None and item.text() != old:
                self.table.blockSignals(True)
                item.setText(old)
                self.table.blockSignals(False)
            return
        if self.before_edit:
            self.before_edit()
        try:
            self.session.set_parameter(key, text)
        except KeyError:
            self.status.setText(f"<span style='color:#c00'>Unknown parameter {key}</span>")
            return
        self._texts[key] = text
        try:
            self.session.parameter_list()
        except Exception as err:
            # keep the table so the value can be corrected here
            self.status.setText(f"<span style='color:#c00'>{key} = {text}: the model does not "
                                f"compile: {err}</span>")
            self.table.blockSignals(True)
            item.setBackground(QColor("#ffe3e3"))
            self.table.blockSignals(False)
            return
        self.reload()


class GlobalsDialog(QDialog):
    """Edit the list of global parameters [{name, value, unit, desc}]."""

    def __init__(self, globals_: list, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Global Parameters")
        self.resize(680, 420)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Global parameters can be used by name in every parameter of the model "
                             "(e.g. a resistance value <i>R_motor</i>)."))
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Name", "Value", "Unit", "Description"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 140)
        self.table.setColumnWidth(1, 140)
        for g in globals_:
            self.add_row(g.get("name", ""), g.get("value", ""), g.get("unit", ""), g.get("desc", ""))
        lay.addWidget(self.table, 1)
        bar = QHBoxLayout()
        add = QPushButton("Add")
        add.clicked.connect(lambda: self.add_row(self._free_name(), "1", "", "", edit=True))
        rem = QPushButton("Remove")
        rem.clicked.connect(self._remove)
        bar.addWidget(add)
        bar.addWidget(rem)
        bar.addStretch(1)
        lay.addLayout(bar)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _free_name(self):
        names = {r["name"] for r in self.values()}
        i = 1
        while f"g{i}" in names:
            i += 1
        return f"g{i}"

    def add_row(self, name, value, unit, desc, edit=False):
        r = self.table.rowCount()
        self.table.insertRow(r)
        for c, v in enumerate((name, value, unit, desc)):
            self.table.setItem(r, c, QTableWidgetItem(str(v)))
        if edit:
            self.table.setCurrentCell(r, 0)
            self.table.editItem(self.table.item(r, 0))

    def _remove(self):
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)

    def values(self) -> list[dict]:
        out = []
        for r in range(self.table.rowCount()):
            vals = [(self.table.item(r, c).text().strip() if self.table.item(r, c) else "") for c in range(4)]
            if not vals[0]:
                continue
            out.append({"name": vals[0], "value": vals[1] or "0", "unit": vals[2], "desc": vals[3]})
        return out

    def _ok(self):
        seen = set()
        for g in self.values():
            if not re.fullmatch(r"[A-Za-z_]\w*", g["name"]) or g["name"] == "t":
                QMessageBox.warning(self, "Global Parameters", f"'{g['name']}' is not a valid name.")
                return
            if g["name"] in seen:
                QMessageBox.warning(self, "Global Parameters", f"'{g['name']}' is defined twice.")
                return
            seen.add(g["name"])
        self.accept()


QUICK_GUIDE = """
<h2>Bondsim quick guide (for 20-sim users)</h2>

<h3>Building a model</h3>
<ul>
<li><b>Place parts:</b> drag a component from the <i>Library</i> (left) onto the diagram, or
double-click it in the library to drop it in the middle of the view. Use the search box to find
parts (e.g. <i>motor</i>, <i>R</i>, <i>PID</i>).</li>
<li><b>Connect:</b> press on a <i>port</i> (the small markers on a part) and drag to another part,
then release. You do not need to hit the port exactly: Bondsim picks the nearest port that fits.
Bond-graph elements (R, C, I, 0, 1, …) have no visible ports: hover over them and start dragging
from their rim.</li>
<li><b>Bonds:</b> the half arrow shows the positive power direction and is drawn in the direction
you dragged: drag from the source towards the element that receives power (Se → 1 → R).
Causality is assigned automatically.</li>
<li><b>Signals</b> (blue lines with arrows) go from an output to an input. <b>Iconic</b> terminals
(electric blue, rotation green, translation orange squares) are connected with plain lines; a
terminal can have several connections (a node).</li>
<li><b>Bend points:</b> Shift-click a connection to add one, drag it to move it, double-click it to
remove it, or right-click → <i>Straighten</i>.</li>
<li><b>Edit:</b> select parts with a click or a rubber band, move them, <i>Cmd+T</i> rotates,
Flip mirrors, <i>Cmd+C / Cmd+V / Cmd+D</i> copy, paste and duplicate, <i>Delete</i> removes.
<i>Cmd+Z</i> undoes everything (also parameter changes).</li>
<li><b>Zoom:</b> Cmd+scroll or pinch, <i>Cmd+= / Cmd+-</i>, <i>Cmd+0</i> fits the diagram.
Scroll or space+drag pans.</li>
</ul>

<h3>Parameters</h3>
<ul>
<li>Select a part: its name and parameters appear in <i>Properties</i> (right). Values may be
expressions (<code>2*pi*50</code>, <code>R1/2</code>) using global parameters or the parameters of
the enclosing submodel.</li>
<li><i>Model › Parameters…</i> lists every parameter of the model in one table (like 20-sim's
parameter editor). <i>Model › Global Parameters…</i> defines shared values.</li>
</ul>

<h3>Submodels and implementations</h3>
<ul>
<li>Select some parts and choose <i>Model › Implode</i> (Cmd+I) to turn them into a submodel; ports are
created for the cut connections. <i>Explode</i> does the reverse.</li>
<li>Double-click a submodel to go inside, use the bar above the diagram (Main › Motor) or
<i>Cmd+↑</i> to go back up. An empty submodel from the library gets its ports from the
<i>Interface</i> parts you put inside it (Signal input/output port, Power port, Electric/Rotation/
Translation port); the name of the port part is the port name.</li>
<li>A submodel can have several <b>implementations</b> (e.g. <i>ideal</i> and <i>with friction</i>).
Switch with the <i>Implementation</i> box above the diagram or in Properties; <i>Add</i> copies the
active one.</li>
</ul>

<h3>Checking and simulating</h3>
<ul>
<li><i>Model › Check Model</i> compiles the model and reports the number of states, or the error
(click the message to jump to the part). <i>Show Equations…</i> shows the differential equations and state-space matrices in your parameter names, rendered as LaTeX, with <i>Copy LaTeX</i> for Overleaf.</li>
<li><i>Model › Start Simulator</i> (Cmd+R) opens the simulator: choose the variables to plot, the
end time and the integration method there, then run.</li>
</ul>

<h3>Analysis</h3>
<ul>
<li><i>Tools › Linearization…</i>: choose an input and an output, get the transfer function,
poles/zeros, Bode plot and step response (like 20-sim's linearization tool). The <i>Symbolic TF (LaTeX)</i> tab gives the same transfer functions in parameter names.</li>
<li><i>Tools › Control Design…</i>: PID tuning, pole placement / LQR on the linear model.</li>
<li><i>Tools › s↔z Converter…</i> converts a transfer function between continuous and discrete
time. A Transfer function block also has <i>Discretize (s→z)…</i> in its properties.</li>
<li><i>Tools › Animation…</i> and <i>Export C/C++ Code…</i> work like their 20-sim counterparts.</li>
</ul>
"""


class QuickGuideDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Bondsim Quick Guide")
        self.resize(720, 760)
        lay = QVBoxLayout(self)
        tb = QTextBrowser()
        tb.setOpenExternalLinks(True)
        tb.setHtml(keys(QUICK_GUIDE))
        lay.addWidget(tb, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        bb.accepted.connect(self.accept)
        lay.addWidget(bb)
