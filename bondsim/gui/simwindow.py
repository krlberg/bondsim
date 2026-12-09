"""Simulator window: run, plot, compare runs, sweep, fit and export.

This is Bondsim's counterpart of 20-sim's Simulator window.  All state lives in
the shared :class:`~bondsim.gui.session.Session`; the plot setup is stored in
``session.project.plots`` (a list of plot specs, see :mod:`bondsim.gui.plotting`).
"""
from __future__ import annotations

import copy
import math
import os

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QElapsedTimer, QEvent, QMimeData, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QDoubleValidator, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QCompleter, QDialog,
    QDialogButtonBox, QDockWidget, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QRadioButton, QSpinBox, QSplitter,
    QStyle, QTableWidget, QTableWidgetItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
    QWidget,
)

from .keys import keys
from ..core import datafile
from ..core.compiler import CompileError
from ..core.fitting import fit as fit_parameters
from ..core.fitting import sweep as sweep_parameter
from ..core.model import DEFAULT_SETTINGS
from ..core.simulator import METHODS, SimulationCancelled, simulate
from .plotting import (
    MEAS_PREFIX, TIME, VAR_MIME, PlotArea, draw_plots, find_measured,
    normalize_spec,
)
from .workers import run_in_thread

NAME_ROLE = Qt.UserRole + 1
FIXED_METHODS = ("euler", "rk4")


# ============================================================== small helpers

def fmt(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return f"{v:.6g}"


class NumEdit(QLineEdit):
    """Line edit for a float (accepts 1e-8 style input). Blank allowed if ``optional``."""

    def __init__(self, value=None, optional=False, parent=None):
        super().__init__(parent)
        self.optional = optional
        v = QDoubleValidator(self)
        v.setNotation(QDoubleValidator.ScientificNotation)
        self.setValidator(v)
        if value is not None:
            self.setValue(value)
        self.textChanged.connect(lambda _t: self._mark())

    def setValue(self, v):
        self.setText("" if v is None else fmt(v))

    def value(self):
        t = self.text().strip().replace(",", ".")
        if not t:
            if self.optional:
                return None
            raise ValueError("value required")
        return float(t)

    def ok(self) -> bool:
        try:
            self.value()
            return True
        except ValueError:
            return False

    def _mark(self):
        self.setStyleSheet("" if self.ok() else "background:#ffe3e3;")


def _float_or_none(text: str):
    text = (text or "").strip().replace(",", ".")
    if not text or text.lower() in ("none", "-"):
        return None
    return float(text)


def _message(parent, title, text, icon=QMessageBox.Warning):
    """Non-blocking message box (keeps tests and the event loop running)."""
    box = QMessageBox(icon, title, text, QMessageBox.Ok, parent)
    box.setTextInteractionFlags(Qt.TextSelectableByMouse)
    box.setAttribute(Qt.WA_DeleteOnClose)
    box.open()
    return box


def group_path(name: str, known_groups=frozenset()) -> tuple[tuple, str]:
    """(group path, leaf label) for a variable name in the variable browser."""
    inner, decorated = name, False
    if ":" in name and name.index(":") <= 2:          # 'e:Motor.L', 'f:Jw'
        inner, decorated = name.split(":", 1)[1], True
    elif name.endswith("]") and "[" in name:           # 'omega[J.b]', 'v[R.n]'
        inner, decorated = name[name.index("[") + 1:-1], True
    parts = tuple(p for p in inner.split(".") if p)
    if decorated:
        if parts in known_groups:
            return parts, name
        return (parts[:-1] if len(parts) > 1 else parts), name
    return parts[:-1], parts[-1] if parts else name


# ============================================================== run properties

class RunPropertiesDialog(QDialog):
    """Start/end time, integration method, step sizes, tolerances, sample time."""

    def __init__(self, settings: dict, has_discrete: bool = False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Run Properties")
        s = dict(DEFAULT_SETTINGS)
        s.update(settings or {})
        form = QFormLayout()
        self.t_start = NumEdit(s["t_start"])
        self.t_end = NumEdit(s["t_end"])
        self.method = QComboBox()
        for k, desc in METHODS.items():
            self.method.addItem(desc, k)
        i = self.method.findData(str(s["method"]).lower())
        self.method.setCurrentIndex(max(0, i))
        self.step = NumEdit(s["step"])
        self.max_step = NumEdit(s["max_step"])
        self.rtol = NumEdit(s["rtol"])
        self.atol = NumEdit(s["atol"])
        self.points = QSpinBox()
        self.points.setRange(2, 2_000_000)
        self.points.setValue(int(s["output_points"]))
        self.ts = NumEdit(s["discrete_ts"])
        ts = float(s["discrete_ts"]) or 1.0
        self.freq = NumEdit(1.0 / ts)
        self.ts.textEdited.connect(self._ts_edited)
        self.freq.textEdited.connect(self._freq_edited)
        tsrow = QHBoxLayout()
        tsrow.addWidget(self.ts, 1)
        tsrow.addWidget(QLabel("s   ="))
        tsrow.addWidget(self.freq, 1)
        tsrow.addWidget(QLabel("Hz"))
        form.addRow("Start time [s]", self.t_start)
        form.addRow("End time [s]", self.t_end)
        form.addRow("Integration method", self.method)
        form.addRow("Fixed step size [s]", self.step)
        form.addRow("Maximum step [s]", self.max_step)
        form.addRow("Relative tolerance", self.rtol)
        form.addRow("Absolute tolerance", self.atol)
        form.addRow("Output points", self.points)
        form.addRow("Discrete sample time", tsrow)
        hint = QLabel(
            "Tip: with discrete controllers (Sample / Hold / discrete blocks) the fixed-step "
            "Runge-Kutta 4 method is usually fastest: pick a step that divides the sample time "
            "(e.g. step = sample time). Adaptive methods restart at every sample instant."
            + ("\n\nThis model contains discrete blocks." if has_discrete else ""))
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#555; padding:6px; background:#f4f6fa; border-radius:4px;")
        self.error = QLabel()
        self.error.setStyleSheet("color:#b00020;")
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(hint)
        lay.addWidget(self.error)
        lay.addWidget(bb)
        self.method.currentIndexChanged.connect(self._method_changed)
        self._method_changed()
        self.resize(460, 0)

    def _ts_edited(self, _t):
        try:
            v = self.ts.value()
            if v > 0:
                self.freq.setValue(1.0 / v)
        except ValueError:
            pass

    def _freq_edited(self, _t):
        try:
            v = self.freq.value()
            if v > 0:
                self.ts.setValue(1.0 / v)
        except ValueError:
            pass

    def _method_changed(self):
        fixed = self.method.currentData() in FIXED_METHODS
        self.step.setEnabled(fixed)
        for w in (self.max_step, self.rtol, self.atol):
            w.setEnabled(not fixed)

    def values(self) -> dict:
        v = {"t_start": self.t_start.value(), "t_end": self.t_end.value(),
             "method": self.method.currentData(), "step": self.step.value(),
             "max_step": self.max_step.value(), "rtol": self.rtol.value(),
             "atol": self.atol.value(), "output_points": int(self.points.value()),
             "discrete_ts": self.ts.value()}
        if v["t_end"] <= v["t_start"]:
            raise ValueError("the end time must be after the start time")
        for k in ("step", "max_step", "rtol", "atol", "discrete_ts"):
            if v[k] <= 0:
                raise ValueError(f"{k.replace('_', ' ')} must be positive")
        return v

    def _accept(self):
        try:
            self.values()
        except ValueError as err:
            self.error.setText(str(err))
            return
        self.accept()


# ============================================================== variable browser

class VariableTree(QTreeWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderHidden(True)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragOnly)
        self.setUniformRowHeights(True)

    def mimeTypes(self):
        return [VAR_MIME, "text/plain"]

    def mimeData(self, items):
        names = [it.data(0, NAME_ROLE) for it in items if it.data(0, NAME_ROLE)]
        md = QMimeData()
        md.setData(VAR_MIME, "\n".join(names).encode())
        md.setText("\n".join(names))
        return md


class VariableBrowser(QWidget):
    """All plottable variables grouped by component, checkable for the selected plot."""

    toggled = Signal(str, bool)
    xChanged = Signal(str)
    propertiesRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter variables…")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._apply_filter)
        self.plot_label = QLabel("Plot 1")
        self.plot_label.setStyleSheet("font-weight:bold;")
        props = QPushButton("Plot Properties…")
        props.clicked.connect(self.propertiesRequested)
        self.xcombo = QComboBox()
        self.xcombo.setEditable(True)
        self.xcombo.setInsertPolicy(QComboBox.NoInsert)
        self.xcombo.setMaxVisibleItems(25)
        self.xcombo.setToolTip("Variable on the horizontal axis of the selected plot "
                               "(e.g. a voltage-vs-speed plot). Default: time.")
        self.xcombo.activated.connect(self._x_activated)
        self.xcombo.lineEdit().editingFinished.connect(self._x_edited)
        self.tree = VariableTree()
        self.tree.itemChanged.connect(self._item_changed)
        top = QHBoxLayout()
        top.addWidget(self.plot_label, 1)
        top.addWidget(props)
        xrow = QHBoxLayout()
        xrow.addWidget(QLabel("x-axis:"))
        xrow.addWidget(self.xcombo, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(top)
        lay.addLayout(xrow)
        lay.addWidget(self.filter)
        lay.addWidget(self.tree, 1)
        hint = QLabel("Tick variables to show them in the selected plot, or drag them onto a plot.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#666; font-size:11px;")
        lay.addWidget(hint)
        self.names: list[str] = []
        self.measured_names: list[str] = []
        self._checked: set[str] = set()
        self._leaves: dict[str, QTreeWidgetItem] = {}
        self._meas_root: QTreeWidgetItem | None = None
        self._x = TIME

    # ---------------------------------------------------------------- build
    def set_names(self, names, measured_names=()):
        names = list(names)
        if names == self.names and list(measured_names) == self.measured_names and self._leaves:
            return
        self.names = names
        self.tree.blockSignals(True)
        self.tree.clear()
        self._leaves = {}
        known = set()
        for n in names:
            gp, _leaf = group_path(n)
            if ":" in n[:3] or n.endswith("]"):
                continue
            for k in range(1, len(gp) + 1):
                known.add(gp[:k])
        groups: dict[tuple, QTreeWidgetItem] = {}

        def group_item(path):
            if not path:
                return self.tree.invisibleRootItem()
            if path not in groups:
                parent = group_item(path[:-1])
                it = QTreeWidgetItem(parent, [path[-1]])
                it.setFlags(Qt.ItemIsEnabled)
                it.setForeground(0, QColor("#22427a"))
                f = it.font(0)
                f.setBold(True)
                it.setFont(0, f)
                groups[path] = it
            return groups[path]

        for n in sorted(names, key=lambda s: (group_path(s, known)[0], group_path(s, known)[1].lower())):
            gp, leaf = group_path(n, known)
            it = QTreeWidgetItem(group_item(gp), [leaf])
            self._setup_leaf(it, n)
        self._meas_root = None
        self.tree.blockSignals(False)
        self.set_measured(measured_names, force=True)
        if len(self._leaves) <= 40:
            self.tree.expandAll()
        else:       # show each component's own variables; port sub-groups stay folded
            tops = [g for g in groups if len(g) == 1]
            if len(tops) <= 15:
                for g in tops:
                    groups[g].setExpanded(True)
        self._apply_filter(self.filter.text())
        self.set_x_options()

    def _setup_leaf(self, it, name):
        it.setData(0, NAME_ROLE, name)
        it.setToolTip(0, name)
        it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable | Qt.ItemIsDragEnabled)
        it.setCheckState(0, Qt.Checked if name in self._checked else Qt.Unchecked)
        self._leaves[name] = it

    def set_measured(self, names, force=False):
        names = list(names)
        if names == self.measured_names and not force:
            return
        self.measured_names = names
        self.tree.blockSignals(True)
        if self._meas_root is not None:
            for i in range(self._meas_root.childCount()):
                self._leaves.pop(self._meas_root.child(i).data(0, NAME_ROLE), None)
            idx = self.tree.indexOfTopLevelItem(self._meas_root)
            if idx >= 0:
                self.tree.takeTopLevelItem(idx)
            self._meas_root = None
        if names:
            root = QTreeWidgetItem(["Measured data"])
            root.setFlags(Qt.ItemIsEnabled)
            root.setForeground(0, QColor("#6a3d00"))
            f = root.font(0)
            f.setBold(True)
            root.setFont(0, f)
            self.tree.insertTopLevelItem(0, root)
            for n in names:
                it = QTreeWidgetItem(root, [n])
                self._setup_leaf(it, MEAS_PREFIX + n)
            root.setExpanded(True)
            self._meas_root = root
        self.tree.blockSignals(False)

    def set_x_options(self):
        cur = self._x
        self.xcombo.blockSignals(True)
        self.xcombo.clear()
        self.xcombo.addItem(TIME)
        self.xcombo.addItems(self.names)
        comp = QCompleter([TIME] + self.names, self.xcombo)
        comp.setFilterMode(Qt.MatchContains)
        comp.setCaseSensitivity(Qt.CaseInsensitive)
        self.xcombo.setCompleter(comp)
        self.xcombo.setCurrentText(cur)
        self.xcombo.blockSignals(False)

    # ---------------------------------------------------------------- state
    def set_plot(self, index: int, spec: dict):
        self.plot_label.setText(f"Plot {index + 1}" + (f": {spec['title']}" if spec.get("title") else ""))
        self._checked = set(spec.get("ys", []))
        self.tree.blockSignals(True)
        for name, it in self._leaves.items():
            it.setCheckState(0, Qt.Checked if name in self._checked else Qt.Unchecked)
        self.tree.blockSignals(False)
        self._x = spec.get("x", TIME)
        self.xcombo.blockSignals(True)
        self.xcombo.setCurrentText(self._x)
        self.xcombo.blockSignals(False)

    def _item_changed(self, it, _col):
        name = it.data(0, NAME_ROLE)
        if not name:
            return
        on = it.checkState(0) == Qt.Checked
        (self._checked.add if on else self._checked.discard)(name)
        self.toggled.emit(name, on)

    def _x_activated(self, _i):
        self._x_edited()

    def _x_edited(self):
        t = self.xcombo.currentText().strip() or TIME
        if t != TIME and t not in self.names:
            self.xcombo.setCurrentText(self._x)
            return
        if t != self._x:
            self._x = t
            self.xChanged.emit(t)

    def _apply_filter(self, text):
        words = [w for w in text.lower().split() if w]

        def visit(it) -> bool:
            name = it.data(0, NAME_ROLE)
            if name:
                vis = all(w in name.lower() for w in words)
            else:
                vis = False
                for i in range(it.childCount()):
                    vis |= visit(it.child(i))
            it.setHidden(not vis)
            if words and not name and vis:
                it.setExpanded(True)
            return vis
        root = self.tree.invisibleRootItem()
        for i in range(root.childCount()):
            visit(root.child(i))


# ============================================================== parameter table

class ParameterTable(QWidget):
    """Quick edit of model parameters (key, value, unit)."""

    edited = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter parameters…")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._apply_filter)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Parameter", "Value", "Unit"])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.Interactive)
        hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.setColumnWidth(1, 90)
        self.table.itemChanged.connect(self._changed)
        self.rerun = QCheckBox("Re-run on change")
        self.rerun.setToolTip("Start a new simulation each time a value is changed here")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        title = QLabel("Parameters")
        title.setStyleSheet("font-weight:bold;")
        lay.addWidget(title)
        lay.addWidget(self.filter)
        lay.addWidget(self.table, 1)
        lay.addWidget(self.rerun)
        self.params: list[dict] = []

    def load(self, params):
        self.params = list(params)
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.params))
        for r, p in enumerate(self.params):
            k = QTableWidgetItem(p["key"])
            k.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            tip = p.get("desc") or ""
            k.setToolTip(f"{p['key']}\n{tip}".strip())
            v = QTableWidgetItem(str(p["text"]))
            v.setToolTip(f"= {fmt(p['value'])}")
            u = QTableWidgetItem(p.get("unit") or "")
            u.setFlags(Qt.ItemIsEnabled)
            u.setForeground(QColor("#666"))
            self.table.setItem(r, 0, k)
            self.table.setItem(r, 1, v)
            self.table.setItem(r, 2, u)
        self.table.blockSignals(False)
        self._apply_filter(self.filter.text())

    def _changed(self, item):
        if item.column() != 1:
            return
        key = self.table.item(item.row(), 0).text()
        text = item.text().strip()
        old = self.params[item.row()]["text"]
        if text == str(old) or not text:
            if not text:
                self.table.blockSignals(True)
                item.setText(str(old))
                self.table.blockSignals(False)
            return
        self.params[item.row()]["text"] = text
        self.edited.emit(key, text)

    def _apply_filter(self, text):
        t = text.lower().strip()
        for r in range(self.table.rowCount()):
            self.table.setRowHidden(r, bool(t) and t not in self.table.item(r, 0).text().lower())


# ============================================================== measured data import

class ImportDataDialog(QDialog):
    """Choose a CSV/TXT file, preview it, pick time and value columns, name them."""

    def __init__(self, session, path: str | None = None, parent=None):
        super().__init__(parent)
        self.session = session
        self.setWindowTitle("Import Measured Data")
        self.names: list[str] = []
        self.data = None
        self.path = ""
        self.added: list[str] = []
        self.file_edit = QLineEdit()
        self.file_edit.setReadOnly(True)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        frow = QHBoxLayout()
        frow.addWidget(QLabel("File:"))
        frow.addWidget(self.file_edit, 1)
        frow.addWidget(browse)
        self.preview = QTableWidget()
        self.preview.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.preview.verticalHeader().setDefaultSectionSize(20)
        self.info = QLabel()
        self.time_col = QComboBox()
        self.cols = QTableWidget(0, 2)
        self.cols.setHorizontalHeaderLabels(["Column", "Name in Bondsim"])
        self.cols.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cols.verticalHeader().setVisible(False)
        self.t_offset = NumEdit(0.0)
        self.t_scale = NumEdit(1.0)
        self.y_scale = NumEdit(1.0)
        self.t_zero = QCheckBox("Start time at 0")
        self.show_in_plot = QCheckBox("Show in the selected plot")
        self.show_in_plot.setChecked(True)
        form = QFormLayout()
        form.addRow("Time column", self.time_col)
        form.addRow("Time scale (t·scale)", self.t_scale)
        form.addRow("Time offset [s] (+)", self.t_offset)
        form.addRow("", self.t_zero)
        form.addRow("Value scale", self.y_scale)
        right = QVBoxLayout()
        right.addLayout(form)
        right.addWidget(QLabel("Value columns to import (tick, and name them):"))
        right.addWidget(self.cols, 1)
        right.addWidget(self.show_in_plot)
        body = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(QLabel("Preview (first 200 rows):"))
        left.addWidget(self.preview, 1)
        left.addWidget(self.info)
        body.addLayout(left, 3)
        body.addLayout(right, 2)
        self.error = QLabel()
        self.error.setStyleSheet("color:#b00020;")
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Import")
        bb.accepted.connect(self.accept_import)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(frow)
        lay.addLayout(body, 1)
        lay.addWidget(self.error)
        lay.addWidget(bb)
        self.resize(900, 560)
        if path:
            self.load(path)

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open measurement file", "",
                                              "Data files (*.csv *.txt *.dat *.tsv);;All files (*)")
        if path:
            self.load(path)

    def load(self, path: str):
        try:
            names, data = datafile.load_table(path)
        except (OSError, ValueError) as err:
            self.error.setText(f"Cannot read {os.path.basename(path)}: {err}")
            return False
        self.path, self.names, self.data = path, list(names), data
        self.file_edit.setText(path)
        self.error.setText("")
        nrow = min(200, len(data))
        self.preview.setRowCount(nrow)
        self.preview.setColumnCount(data.shape[1])
        self.preview.setHorizontalHeaderLabels(self.names)
        for r in range(nrow):
            for c in range(data.shape[1]):
                self.preview.setItem(r, c, QTableWidgetItem(fmt(data[r, c])))
        self.info.setText(f"{len(data)} rows × {data.shape[1]} columns")
        self.time_col.clear()
        self.time_col.addItems(self.names)
        tcol = next((i for i, n in enumerate(self.names) if n.lower().strip() in ("time", "t", "t [s]", "time [s]")), 0)
        self.time_col.setCurrentIndex(tcol)
        base = os.path.splitext(os.path.basename(path))[0]
        self.cols.setRowCount(len(self.names))
        for i, n in enumerate(self.names):
            it = QTableWidgetItem(n)
            it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if (i != tcol and data.shape[1] <= 3) else Qt.Unchecked)
            self.cols.setItem(i, 0, it)
            self.cols.setItem(i, 1, QTableWidgetItem(f"{base}.{n}" if data.shape[1] > 2 else base))
        return True

    def set_columns(self, time_col: int, value_cols, names=None):
        """Programmatic column choice (used by tests and the fitting dialog)."""
        self.time_col.setCurrentIndex(time_col)
        for i in range(self.cols.rowCount()):
            self.cols.item(i, 0).setCheckState(Qt.Checked if i in value_cols else Qt.Unchecked)
        for i, n in zip(value_cols, names or []):
            self.cols.item(i, 1).setText(n)

    def accept_import(self):
        if self.data is None:
            self.error.setText("Choose a file first.")
            return
        try:
            ts, to, ys = self.t_scale.value(), self.t_offset.value(), self.y_scale.value()
        except ValueError:
            self.error.setText("Invalid scale or offset.")
            return
        tc = self.time_col.currentIndex()
        t = self.data[:, tc] * ts
        if self.t_zero.isChecked():
            t = t - t[0]
        t = t + to
        chosen = [i for i in range(self.cols.rowCount()) if self.cols.item(i, 0).checkState() == Qt.Checked
                  and i != tc]
        if not chosen:
            self.error.setText("Tick at least one value column (other than the time column).")
            return
        order = np.argsort(t, kind="stable")
        self.added = []
        for i in chosen:
            name = self.cols.item(i, 1).text().strip() or self.names[i]
            self.session.add_measured(name, t[order].copy(), (self.data[:, i] * ys)[order].copy(), self.path)
            self.added.append(name)
        self.accept()


# ============================================================== sweep

class SweepDialog(QDialog):
    def __init__(self, params: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Parameter Sweep")
        self.params = params
        self.param = QComboBox()
        for p in params:
            unit = f" {p['unit']}" if p.get("unit") else ""
            self.param.addItem(f"{p['key']}  (= {fmt(p['value'])}{unit})", p["key"])
        self.param.setMaxVisibleItems(25)
        self.param.currentIndexChanged.connect(self._prefill)
        self.rb_range = QRadioButton("Range")
        self.rb_list = QRadioButton("Explicit list")
        self.rb_range.setChecked(True)
        self.start = NumEdit()
        self.stop = NumEdit()
        self.count = QSpinBox()
        self.count.setRange(2, 12)
        self.count.setValue(3)
        self.count.setToolTip("At most 12 runs are kept")
        self.log = QCheckBox("Logarithmic spacing")
        self.values_edit = QLineEdit()
        self.values_edit.setPlaceholderText("e.g. 0.5, 1, 2, 5")
        self.keep = QCheckBox("Keep existing runs")
        self.preview = QLabel()
        self.preview.setWordWrap(True)
        self.preview.setStyleSheet("color:#444;")
        self.error = QLabel()
        self.error.setStyleSheet("color:#b00020;")
        g = QGridLayout()
        g.addWidget(QLabel("Parameter"), 0, 0)
        g.addWidget(self.param, 0, 1, 1, 3)
        g.addWidget(self.rb_range, 1, 0)
        g.addWidget(QLabel("from"), 1, 1)
        g.addWidget(self.start, 1, 2)
        g.addWidget(QLabel("to"), 2, 1)
        g.addWidget(self.stop, 2, 2)
        g.addWidget(QLabel("count"), 3, 1)
        g.addWidget(self.count, 3, 2)
        g.addWidget(self.log, 4, 2)
        g.addWidget(self.rb_list, 5, 0)
        g.addWidget(self.values_edit, 5, 1, 1, 3)
        for w in (self.start, self.stop, self.values_edit):
            w.textChanged.connect(self._update_preview)
        for w in (self.count,):
            w.valueChanged.connect(self._update_preview)
        for w in (self.log, self.rb_range, self.rb_list):
            w.toggled.connect(self._update_preview)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Run Sweep")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(g)
        lay.addWidget(self.keep)
        lay.addWidget(self.preview)
        lay.addWidget(self.error)
        lay.addWidget(bb)
        self._prefill()
        self.resize(520, 0)

    def _prefill(self):
        i = self.param.currentIndex()
        if i < 0:
            return
        v = float(self.params[i]["value"])
        if v == 0:
            self.start.setValue(-1.0)
            self.stop.setValue(1.0)
        else:
            self.start.setValue(0.5 * v)
            self.stop.setValue(1.5 * v)
        self._update_preview()

    def key(self) -> str:
        return self.param.currentData()

    def sweep_values(self) -> list[float]:
        if self.rb_list.isChecked():
            parts = [p for p in self.values_edit.text().replace(";", ",").replace(" ", ",").split(",") if p.strip()]
            vals = [float(p) for p in parts]
            if not vals:
                raise ValueError("enter at least one value")
            if len(vals) > 12:
                raise ValueError("at most 12 values (only 12 runs are kept)")
            return vals
        a, b, n = self.start.value(), self.stop.value(), self.count.value()
        if self.log.isChecked():
            if a <= 0 or b <= 0:
                raise ValueError("logarithmic spacing needs positive start and stop values")
            return list(np.geomspace(a, b, n))
        return list(np.linspace(a, b, n))

    def _update_preview(self, *_):
        try:
            self.preview.setText("Values: " + ", ".join(fmt(v) for v in self.sweep_values()))
            self.error.setText("")
        except ValueError as err:
            self.preview.setText("")
            self.error.setText(str(err))

    def _accept(self):
        try:
            self.sweep_values()
        except ValueError as err:
            self.error.setText(str(err))
            return
        self.accept()


# ============================================================== exports

class ExportDataDialog(QDialog):
    def __init__(self, names, preselect=(), parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export Data (CSV)")
        self.list = QTableWidget(len(names), 1)
        self.list.horizontalHeader().setVisible(False)
        self.list.verticalHeader().setVisible(False)
        self.list.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.list.verticalHeader().setDefaultSectionSize(20)
        pre = set(preselect)
        for i, n in enumerate(names):
            it = QTableWidgetItem(n)
            it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if n in pre else Qt.Unchecked)
            self.list.setItem(i, 0, it)
        filt = QLineEdit()
        filt.setPlaceholderText("Filter…")
        filt.textChanged.connect(lambda t: [self.list.setRowHidden(i, t.lower() not in self.list.item(i, 0).text().lower())
                                            for i in range(self.list.rowCount())])
        b_all = QPushButton("All visible")
        b_none = QPushButton("None")
        b_all.clicked.connect(lambda: self._set_all(True))
        b_none.clicked.connect(lambda: self._set_all(False))
        row = QHBoxLayout()
        row.addWidget(filt, 1)
        row.addWidget(b_all)
        row.addWidget(b_none)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Save CSV…")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Variables of the last run to export (time is always the first column):"))
        lay.addLayout(row)
        lay.addWidget(self.list, 1)
        lay.addWidget(bb)
        self.resize(420, 520)

    def _set_all(self, on):
        for i in range(self.list.rowCount()):
            if not self.list.isRowHidden(i):
                self.list.item(i, 0).setCheckState(Qt.Checked if on else Qt.Unchecked)

    def selected(self):
        return [self.list.item(i, 0).text() for i in range(self.list.rowCount())
                if self.list.item(i, 0).checkState() == Qt.Checked]


FIGURE_PRESETS = {
    "Slide, full width (16:9)": (30.0, 15.0, 150, 16.0),
    "Slide, half width": (15.0, 13.0, 200, 13.0),
    "Report / paper column": (16.0, 9.0, 300, 9.0),
    "Poster": (40.0, 25.0, 200, 22.0),
}


MAX_FIGURE_PIXELS = 20000     # longest side of an exported PNG (Agg refuses > 2**16)


class ExportFigureDialog(QDialog):
    def __init__(self, screen_cm=(25.0, 16.0), parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export Figure")
        self.preset = QComboBox()
        self.preset.addItems(list(FIGURE_PRESETS) + ["Same as screen", "Custom"])
        self.fmt = QComboBox()
        self.fmt.addItems(["PNG", "SVG", "PDF"])
        self.w = NumEdit(30.0)
        self.h = NumEdit(15.0)
        self.dpi = QSpinBox()
        self.dpi.setRange(50, 1200)
        self.font = NumEdit(16.0)
        self.lw = NumEdit(1.5)
        self._screen = screen_cm
        form = QFormLayout()
        form.addRow("Preset", self.preset)
        form.addRow("Format", self.fmt)
        form.addRow("Width [cm]", self.w)
        form.addRow("Height [cm]", self.h)
        form.addRow("Resolution [dpi] (PNG)", self.dpi)
        form.addRow("Font size [pt]", self.font)
        form.addRow("Line width scale", self.lw)
        self.preset.currentTextChanged.connect(self._preset)
        self._preset(self.preset.currentText())
        note = QLabel("Tip: for slides keep the figure size close to the size it will appear on the "
                      "slide so the fonts stay readable; SVG/PDF scale without blur.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#555;")
        self.error = QLabel()
        self.error.setStyleSheet("color:#b00020;")
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Save…")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(note)
        lay.addWidget(self.error)
        lay.addWidget(bb)
        self.resize(380, 0)

    def _preset(self, name):
        if name in FIGURE_PRESETS:
            w, h, dpi, fs = FIGURE_PRESETS[name]
            self.lw.setValue(1.5 if fs >= 13 else 1.0)
        elif name == "Same as screen":
            w, h = self._screen
            dpi, fs = 150, 9.0
            self.lw.setValue(1.0)
        else:
            return
        self.w.setValue(w)
        self.h.setValue(h)
        self.dpi.setValue(dpi)
        self.font.setValue(fs)

    def options(self) -> dict:
        """The chosen options; raises ValueError for missing or non-positive values."""
        fields = (("width", self.w), ("height", self.h), ("font size", self.font), ("line width scale", self.lw))
        vals = {}
        for name, edit in fields:
            try:
                vals[name] = edit.value()
            except ValueError:
                raise ValueError(f"enter a {name}") from None
            if not vals[name] > 0:
                raise ValueError(f"the {name} must be positive")
        dpi = int(self.dpi.value())
        if self.fmt.currentText() == "PNG":
            px = max(vals["width"], vals["height"]) / 2.54 * dpi
            if px > MAX_FIGURE_PIXELS:
                raise ValueError(f"the image would be {px:.0f} pixels wide: use a smaller size or resolution")
            if min(vals["width"], vals["height"]) / 2.54 * dpi < 10:
                raise ValueError("the image would be less than 10 pixels: use a larger size or resolution")
        return {"format": self.fmt.currentText().lower(), "width_cm": vals["width"],
                "height_cm": vals["height"], "dpi": dpi,
                "font_size": vals["font size"], "line_scale": vals["line width scale"]}

    def _accept(self):
        try:
            self.options()
        except ValueError as err:
            self.error.setText(str(err))
            return
        self.error.setText("")
        self.accept()


class PlotPropertiesDialog(QDialog):
    def __init__(self, spec: dict, measured_names=(), parent=None):
        super().__init__(parent)
        self.setWindowTitle("Plot Properties")
        self.spec = normalize_spec(spec)
        self.title = QLineEdit(self.spec["title"])
        self.xlabel = QLineEdit(self.spec["xlabel"])
        self.xlabel.setPlaceholderText("default: variable name")
        self.ylabel = QLineEdit(self.spec["ylabel"])
        self.ylabel.setPlaceholderText("default: variable names")
        self.grid = QCheckBox("Grid")
        self.grid.setChecked(self.spec["grid"])
        self.legend = QCheckBox("Legend")
        self.legend.setChecked(self.spec["legend"])
        self.meas_style = QComboBox()
        self.meas_style.addItem("Markers", "markers")
        self.meas_style.addItem("Thin line", "line")
        self.meas_style.setCurrentIndex(0 if self.spec["meas_style"] == "markers" else 1)
        self.ys = QPlainTextEdit("\n".join(self.spec["ys"]))
        self.ys.setToolTip("One variable per line; measured data as 'meas:<name>'")
        form = QFormLayout()
        form.addRow("Title", self.title)
        form.addRow("x-axis label", self.xlabel)
        form.addRow("y-axis label", self.ylabel)
        row = QHBoxLayout()
        row.addWidget(self.grid)
        row.addWidget(self.legend)
        form.addRow("", row)
        form.addRow("Measured data style", self.meas_style)
        form.addRow("Curves", self.ys)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(bb)
        self.resize(460, 0)

    def values(self) -> dict:
        return {"title": self.title.text().strip(), "xlabel": self.xlabel.text().strip(),
                "ylabel": self.ylabel.text().strip(), "grid": self.grid.isChecked(),
                "legend": self.legend.isChecked(), "meas_style": self.meas_style.currentData(),
                "ys": [ln.strip() for ln in self.ys.toPlainText().splitlines() if ln.strip()]}


# ============================================================== curve fitting

class FitDialog(QDialog):
    """Fit model parameters so a model variable follows measured data."""

    COLS = ["Fit", "Parameter", "Current", "Initial", "Lower", "Upper", "Fitted"]

    def __init__(self, session, sim_window=None, parent=None):
        super().__init__(parent)
        self.session = session
        self.sim_window = sim_window
        self.setWindowTitle("Curve Fitting")
        self.setModal(False)
        self.worker = None
        self.fit_result = None
        self.initial_result = None
        self.cm = None
        # -- measured data
        self.meas = QComboBox()
        b_import = QPushButton("Import…")
        b_import.clicked.connect(self._import)
        mrow = QHBoxLayout()
        mrow.addWidget(self.meas, 1)
        mrow.addWidget(b_import)
        self.t_offset = NumEdit(0.0)
        self.t_scale = NumEdit(1.0)
        self.y_scale = NumEdit(1.0)
        self.target = QComboBox()
        self.target.setEditable(True)
        self.target.setInsertPolicy(QComboBox.NoInsert)
        self.target.setMaxVisibleItems(25)
        self.t_from = NumEdit(optional=True)
        self.t_to = NumEdit(optional=True)
        self.t_from.setPlaceholderText("all")
        self.t_to.setPlaceholderText("all")
        trow = QHBoxLayout()
        trow.addWidget(self.t_from)
        trow.addWidget(QLabel("to"))
        trow.addWidget(self.t_to)
        trow.addWidget(QLabel("s"))
        self.max_nfev = QSpinBox()
        self.max_nfev.setRange(5, 5000)
        self.max_nfev.setValue(200)
        gm = QGroupBox("Measured data")
        fm = QFormLayout(gm)
        fm.addRow("Data set", mrow)
        fm.addRow("Time scale / offset", self._pair(self.t_scale, self.t_offset))
        fm.addRow("Value scale", self.y_scale)
        gt = QGroupBox("Model")
        ft = QFormLayout(gt)
        ft.addRow("Variable to match", self.target)
        ft.addRow("Time range", trow)
        ft.addRow("Max. evaluations", self.max_nfev)
        # -- parameters
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        self.pfilter = QLineEdit()
        self.pfilter.setPlaceholderText("Filter parameters…")
        self.pfilter.setClearButtonEnabled(True)
        self.pfilter.textChanged.connect(self._filter_params)
        gp = QGroupBox("Parameters (tick the ones to estimate; blank bound = unbounded)")
        lp = QVBoxLayout(gp)
        lp.addWidget(self.pfilter)
        lp.addWidget(self.table)
        left = QVBoxLayout()
        left.addWidget(gm)
        left.addWidget(gt)
        left.addWidget(gp, 1)
        # -- plot and results
        self.figure = Figure(figsize=(6, 4), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.result_text = QLabel("Choose measured data, the model variable and the parameters, then press Fit.")
        self.result_text.setWordWrap(True)
        self.result_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.result_text.setStyleSheet("padding:6px; background:#f4f6fa; border-radius:4px;")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(10)
        right = QVBoxLayout()
        right.addWidget(self.canvas, 1)
        right.addWidget(self.progress)
        right.addWidget(self.result_text)
        body = QHBoxLayout()
        lw = QWidget()
        lw.setLayout(left)
        rw = QWidget()
        rw.setLayout(right)
        split = QSplitter()
        split.addWidget(lw)
        split.addWidget(rw)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        body.addWidget(split)
        # -- buttons
        self.b_fit = QPushButton("Fit")
        self.b_fit.setDefault(True)
        self.b_stop = QPushButton("Stop")
        self.b_apply = QPushButton("Apply to Model")
        self.b_show = QPushButton("Show in Simulator")
        b_close = QPushButton("Close")
        self.b_fit.clicked.connect(self.start_fit)
        self.b_stop.clicked.connect(self.stop)
        self.b_apply.clicked.connect(self.apply_to_model)
        self.b_show.clicked.connect(self.show_in_simulator)
        b_close.clicked.connect(self.close)
        brow = QHBoxLayout()
        brow.addWidget(self.b_fit)
        brow.addWidget(self.b_stop)
        brow.addStretch(1)
        brow.addWidget(self.b_apply)
        brow.addWidget(self.b_show)
        brow.addWidget(b_close)
        lay = QVBoxLayout(self)
        lay.addLayout(body, 1)
        lay.addLayout(brow)
        self.meas.currentIndexChanged.connect(lambda _i: self.draw())
        self.resize(1250, 760)
        self.reload()
        self._set_busy(False)

    @staticmethod
    def _pair(a, b):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(a)
        h.addWidget(QLabel("+"))
        h.addWidget(b)
        return w

    # ---------------------------------------------------------------- data
    def reload(self):
        """(Re)read measured data sets, model variables and parameters."""
        cur = self.meas.currentText()
        self.meas.blockSignals(True)
        self.meas.clear()
        for m in self.session.measured:
            self.meas.addItem(m["name"])
        if cur:
            i = self.meas.findText(cur)
            if i >= 0:
                self.meas.setCurrentIndex(i)
        self.meas.blockSignals(False)
        try:
            self.cm = self.session.compile()
            params = self.session.parameter_list()
        except Exception as err:  # noqa: BLE001 - CompileError or an unexpected compiler failure
            self.result_text.setText(f"<b>The model has errors:</b> {err}")
            self.cm, params = None, []
        if self.cm is not None:
            tcur = self.target.currentText()
            self.target.clear()
            self.target.addItems(list(self.cm.obs_names))
            comp = QCompleter(list(self.cm.obs_names), self.target)
            comp.setFilterMode(Qt.MatchContains)
            comp.setCaseSensitivity(Qt.CaseInsensitive)
            self.target.setCompleter(comp)
            if tcur:
                self.target.setCurrentText(tcur)
        checked = set(self.checked_keys())
        self.table.setRowCount(len(params))
        for r, p in enumerate(params):
            v = float(p["value"])
            if v > 0:
                lo, hi = v / 10, v * 10
            elif v < 0:
                lo, hi = v * 10, v / 10
            else:
                lo = hi = None
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            chk.setCheckState(Qt.Checked if p["key"] in checked else Qt.Unchecked)
            key = QTableWidgetItem(p["key"])
            key.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            unit = f" [{p['unit']}]" if p.get("unit") else ""
            key.setToolTip(f"{p['key']}{unit}\n{p.get('desc', '')}")
            cur_it = QTableWidgetItem(fmt(v))
            cur_it.setFlags(Qt.ItemIsEnabled)
            items = [chk, key, cur_it, QTableWidgetItem(fmt(v)),
                     QTableWidgetItem("" if lo is None else fmt(lo)),
                     QTableWidgetItem("" if hi is None else fmt(hi)), QTableWidgetItem("")]
            items[6].setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            for c, it in enumerate(items):
                self.table.setItem(r, c, it)
        self._filter_params(self.pfilter.text())
        self.draw()

    def _filter_params(self, text):
        t = text.lower().strip()
        for r in range(self.table.rowCount()):
            self.table.setRowHidden(r, bool(t) and t not in self.table.item(r, 1).text().lower())

    def _import(self):
        dlg = ImportDataDialog(self.session, parent=self)
        dlg.show_in_plot.setChecked(False)
        if dlg.exec() == QDialog.Accepted and dlg.added:
            self.reload()
            self.meas.setCurrentText(dlg.added[0])

    def set_measured(self, name: str):
        self.reload()
        self.meas.setCurrentText(name)

    def set_target(self, name: str):
        self.target.setCurrentText(name)

    def _row(self, key):
        for r in range(self.table.rowCount()):
            if self.table.item(r, 1).text() == key:
                return r
        raise KeyError(key)

    def set_param(self, key, fit=True, initial=None, lower="keep", upper="keep"):
        r = self._row(key)
        self.table.item(r, 0).setCheckState(Qt.Checked if fit else Qt.Unchecked)
        if initial is not None:
            self.table.item(r, 3).setText(fmt(initial))
        if lower != "keep":
            self.table.item(r, 4).setText("" if lower is None else fmt(lower))
        if upper != "keep":
            self.table.item(r, 5).setText("" if upper is None else fmt(upper))

    def checked_keys(self):
        return [self.table.item(r, 1).text() for r in range(self.table.rowCount())
                if self.table.item(r, 0).checkState() == Qt.Checked]

    def fit_params(self):
        out = []
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).checkState() != Qt.Checked:
                continue
            key = self.table.item(r, 1).text()
            try:
                x0 = float(self.table.item(r, 3).text())
                lo = _float_or_none(self.table.item(r, 4).text())
                hi = _float_or_none(self.table.item(r, 5).text())
            except ValueError:
                raise ValueError(f"invalid initial value or bound for {key}") from None
            if lo is not None and hi is not None and lo >= hi:
                raise ValueError(f"lower bound must be below the upper bound for {key}")
            if (lo is not None and x0 < lo) or (hi is not None and x0 > hi):
                raise ValueError(f"the initial value of {key} is outside its bounds")
            out.append((key, x0, lo, hi))
        return out

    def measured_data(self):
        m = find_measured(self.session.measured, self.meas.currentText())
        if m is None:
            return None, None
        t = np.asarray(m["t"], float) * self.t_scale.value() + self.t_offset.value()
        y = np.asarray(m["y"], float) * self.y_scale.value()
        return t, y

    # ---------------------------------------------------------------- run
    def _set_busy(self, busy):
        self.b_fit.setEnabled(not busy)
        self.b_stop.setEnabled(busy)
        self.b_apply.setEnabled(not busy and self.fit_result is not None)
        self.b_show.setEnabled(not busy and self.fit_result is not None)

    def is_running(self):
        return self.worker is not None

    def start_fit(self):
        if self.worker is not None:
            return
        try:
            self.cm = self.session.compile()
            t, y = self.measured_data()
            if t is None:
                raise ValueError("choose (or import) a measured data set")
            target = self.target.currentText().strip()
            if target not in self.cm.obs_names:
                raise ValueError(f"unknown model variable '{target}'")
            params = self.fit_params()
            if not params:
                raise ValueError("tick at least one parameter to fit")
            rng = None
            a, b = self.t_from.value(), self.t_to.value()
            if a is not None or b is not None:
                rng = (-np.inf if a is None else a, np.inf if b is None else b)
        except Exception as err:  # noqa: BLE001 - model errors and invalid settings
            self.result_text.setText(f"<span style='color:#b00020'><b>Cannot fit:</b> {err}</span>")
            return
        cm = self.cm
        settings = self.session.settings()
        nfev = int(self.max_nfev.value())
        self.fit_result = None
        self._target, self._t, self._y = target, t, y

        def job(progress, cancelled):
            def prog(f):
                if cancelled():
                    raise SimulationCancelled()
                progress(f)
            s = dict(settings)
            s["t_start"] = min(float(s.get("t_start", 0.0)), float(t[0]))
            s["t_end"] = max(float(t[-1]), s["t_start"] + 1e-9)
            init = simulate(cm, s, {k: x0 for k, x0, _lo, _hi in params}, cancel=cancelled, label="initial")
            res = fit_parameters(cm, settings, params, target, t, y, progress=prog, cancel=cancelled,
                                 max_nfev=nfev, t_range=rng)
            return init, res

        self.progress.setValue(0)
        self.result_text.setText("Fitting… (each step runs a full simulation)")
        self._set_busy(True)
        self.worker = run_in_thread(self, job, on_done=self._done, on_error=self._failed,
                                    on_progress=lambda f: self.progress.setValue(int(1000 * f)))

    def stop(self):
        if self.worker is not None:
            self.worker.cancel()
            self.result_text.setText("Stopping…")

    def _done(self, value):
        self.worker = None
        self.initial_result, self.fit_result = value
        fr = self.fit_result
        for k, v in fr.values.items():
            r = self._row(k)
            self.table.item(r, 6).setText(fmt(v))
            self.table.item(r, 6).setForeground(QColor("#0a6b2a"))
        vals = "<br>".join(f"&nbsp;&nbsp;<b>{k}</b> = {v:.6g}" for k, v in fr.values.items())
        yr = float(np.ptp(self._y)) or 1.0
        status = "converged" if fr.success else "stopped"
        self.result_text.setText(
            f"<b>Fit {status}</b> after {fr.nfev} evaluations: {fr.message}<br>{vals}<br>"
            f"RMS error = {fr.rms:.4g} ({100 * fr.rms / yr:.2f}% of the measured range)")
        self.progress.setValue(1000)
        self._set_busy(False)
        self.draw()

    def _failed(self, msg):
        self.worker = None
        self._set_busy(False)
        self.progress.setValue(0)
        if msg == "cancelled":
            self.result_text.setText("Fit stopped.")
        else:
            self.result_text.setText(f"<span style='color:#b00020'><b>Fit failed:</b> {msg}</span>")

    def draw(self):
        fig = self.figure
        fig.clear()
        ax = fig.add_subplot(111)
        try:
            t, y = self.measured_data()
        except ValueError:
            t = y = None
        target = self.target.currentText()
        if t is not None:
            every = max(1, len(t) // 400)
            ax.plot(t, y, ls="none", marker="o", ms=3, mfc="none", mec="#222", mew=0.8, markevery=every,
                    label=f"{self.meas.currentText()} (measured)")
        if self.initial_result is not None and target in self.initial_result:
            ax.plot(self.initial_result.t, self.initial_result[target], color="#888", ls="--", lw=1.2,
                    label="model, initial values")
        if self.fit_result is not None and target in self.fit_result.result:
            r = self.fit_result.result
            ax.plot(r.t, r[target], color="#d62728", lw=1.8, label="model, fitted")
        ax.set_xlabel("time [s]")
        ax.set_ylabel(target or "value")
        ax.grid(True, color="#d8d8d8", lw=0.6)
        if ax.get_lines():
            ax.legend(loc="best", fontsize=8)
        else:
            ax.text(0.5, 0.5, "no measured data selected", transform=ax.transAxes, ha="center", color="#888")
        ax.set_title("Measured vs model", fontsize=10, fontweight="bold")
        self.canvas.draw_idle()

    def apply_to_model(self):
        if self.fit_result is None:
            return
        for k, v in self.fit_result.values.items():
            self.session.set_parameter(k, f"{v:.6g}")
        self.result_text.setText(self.result_text.text() + "<br><i>Applied to the model.</i>")
        self.reload()
        if self.sim_window is not None:
            self.sim_window.mark_stale()

    def show_in_simulator(self):
        if self.fit_result is None:
            return
        self.session.add_result(self.fit_result.result, keep_previous=True)
        if self.sim_window is not None:
            sw = self.sim_window
            spec = sw.plots.current()
            name = MEAS_PREFIX + self.meas.currentText()
            ys = list(spec["ys"])
            for y in (self._target, name):
                if y not in ys:
                    ys.append(y)
            sw.plots.set_variables(sw.plots.selected, ys)
            sw.raise_()

    def closeEvent(self, ev):
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait(3000)
        super().closeEvent(ev)


# ============================================================== main window

class SimulatorWindow(QMainWindow):
    """Run simulations and plot results (20-sim Simulator equivalent)."""

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.setWindowTitle("Simulator — Bondsim")
        self.resize(1300, 850)
        self._worker = None
        self._job_kind = ""
        self._rerun_pending = False
        self._stale = True
        self._last_error = ""
        self._fit_dialog = None
        self._anim = None
        self.plots = PlotArea()
        self.setCentralWidget(self.plots)
        self.browser = VariableBrowser()
        self.params = ParameterTable()
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.browser)
        split.addWidget(self.params)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([520, 300])
        dock = QDockWidget("Variables", self)
        dock.setObjectName("variables")
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dock.setWidget(split)
        dock.setMinimumWidth(280)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)
        self.resizeDocks([dock], [320], Qt.Horizontal)
        self._build_actions()
        self._build_statusbar()
        # wiring
        self.plots.selectionChanged.connect(self._plot_selected)
        self.plots.specsChanged.connect(self._specs_changed)
        self.plots.propertiesRequested.connect(self.plot_properties)
        self.browser.toggled.connect(lambda n, on: self.plots.toggle_variable(n, on))
        self.browser.xChanged.connect(lambda x: self.plots.set_x(x))
        self.browser.propertiesRequested.connect(lambda: self.plot_properties(self.plots.selected))
        self.params.edited.connect(self._param_edited)
        session.projectChanged.connect(self.mark_stale)
        session.projectReplaced.connect(self._project_replaced)
        session.resultsChanged.connect(self._results_changed)
        self._elapsed = QElapsedTimer()
        self._tick = QTimer(self)
        self._tick.setInterval(100)
        self._tick.timeout.connect(self._update_elapsed)
        self._project_replaced()

    # ---------------------------------------------------------------- UI build
    def _build_actions(self):
        st = self.style()

        def act(text, slot, tip="", shortcut=None, icon=None, checkable=False):
            a = QAction(text, self)
            if icon is not None:
                a.setIcon(st.standardIcon(icon))
            if tip:
                a.setToolTip(tip)
                a.setStatusTip(tip)
            if shortcut:
                a.setShortcuts([QKeySequence(s) for s in (shortcut if isinstance(shortcut, list) else [shortcut])])
                a.setShortcutContext(Qt.WindowShortcut)
            a.setCheckable(checkable)
            if slot is not None:
                a.triggered.connect(slot)
            self.addAction(a)
            return a

        self.act_run = act("Run", self.run, keys("Run the simulation (Cmd+R / F5)"), ["Ctrl+R", "F5"],
                           QStyle.SP_MediaPlay)
        self.act_stop = act("Stop", self.stop, "Stop the running simulation, sweep or fit", "Esc",
                            QStyle.SP_MediaStop)
        self.act_props = act("Run Properties…", self.run_properties,
                             "Simulation time, integration method, step size, sample time", "Ctrl+Shift+R")
        self.act_keep = act("Keep Runs", None, "Keep previous runs and overlay them with the new one",
                            checkable=True)
        self.act_clear = act("Clear Runs", lambda: self.session.clear_results(), "Remove all stored runs")
        self.act_sweep = act("Sweep…", self.parameter_sweep, "Run the model for several values of a parameter")
        self.act_fit = act("Curve Fit…", self.curve_fitting,
                           "Estimate parameters so the model matches measured data")
        self.act_import = act("Import Data…", self.import_measured, "Load measured data (CSV/TXT) for plotting and fitting")
        self.act_export = act("Export Data…", self.export_data, "Save variables of the last run as CSV",
                              icon=QStyle.SP_DialogSaveButton)
        self.act_figure = act("Export Figure…", self.export_figure_dialog, "Save the plots as PNG, SVG or PDF")
        self.act_add = act("Add Plot", lambda: self.plots.add_plot(), "Add a subplot below the others")
        self.act_remove = act("Remove Plot", lambda: self.plots.remove_plot(), "Remove the selected subplot")
        self.act_plotprops = act("Plot Properties…", lambda: self.plot_properties(self.plots.selected),
                                 "Title, axis labels, grid, legend of the selected plot")
        self.act_cursor = act("Data Cursor", self._toggle_cursor,
                              "Click in a plot to read all curve values at that point (right-click clears)",
                              checkable=True)
        self.act_cursor.setChecked(True)
        self.act_anim = act("Animation…", self.open_animation, "2D animation of the last run")
        self.act_stop.setEnabled(False)

        tb = self.addToolBar("Simulation")
        tb.setObjectName("simtoolbar")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        for a in (self.act_run, self.act_stop, self.act_props, None, self.act_keep, self.act_clear, None,
                  self.act_sweep, self.act_fit, None, self.act_import, self.act_export, self.act_figure, None,
                  self.act_add, self.act_remove, self.act_cursor):
            if a is None:
                tb.addSeparator()
            else:
                tb.addAction(a)
        mb = self.menuBar()
        m = mb.addMenu("Simulation")
        for a in (self.act_run, self.act_stop, self.act_props, None, self.act_keep, self.act_clear, None,
                  self.act_sweep, self.act_fit, None, self.act_anim):
            m.addSeparator() if a is None else m.addAction(a)
        m = mb.addMenu("Plot")
        for a in (self.act_add, self.act_remove, self.act_plotprops, self.act_cursor, None, self.act_figure):
            m.addSeparator() if a is None else m.addAction(a)
        m = mb.addMenu("Data")
        for a in (self.act_import, self.act_export):
            m.addAction(a)

    def _build_statusbar(self):
        sb = self.statusBar()
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFixedWidth(180)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        self.elapsed_label = QLabel("")
        self.elapsed_label.setMinimumWidth(110)
        sb.addPermanentWidget(self.progress)
        sb.addPermanentWidget(self.elapsed_label)

    # ---------------------------------------------------------------- model/project
    def mark_stale(self):
        self._stale = True
        if self.isVisible() and self.isActiveWindow() and not self.is_running():
            QTimer.singleShot(300, self._refresh_if_stale)

    def _refresh_if_stale(self):
        if self._stale and not self.is_running():
            self.refresh_model()

    def refresh_model(self, show_error=False):
        """Compile (cached) and update the variable browser and parameter table."""
        self._stale = False
        try:
            cm = self.session.compile()
        except CompileError as err:
            self._compile_failed(err, show_error)
            if self.session.last_result is not None:
                self.browser.set_names(self.session.last_result.names, self._measured_names())
            return None
        except Exception as err:  # unexpected compiler failure: report, never crash
            self._compile_failed(err, show_error)
            return None
        self.browser.set_names(cm.obs_names, self._measured_names())
        try:
            self.params.load(self.session.parameter_list())
        except Exception:
            pass
        self.browser.set_plot(self.plots.selected, self.plots.current())
        return cm

    def _compile_failed(self, err, show_box):
        msg = str(err) or type(err).__name__
        self._last_error = msg
        self.statusBar().showMessage(f"Model error: {msg.splitlines()[0]}", 15000)
        if show_box:
            _message(self, "Model cannot be simulated", f"The model could not be compiled:\n\n{msg}",
                     QMessageBox.Critical)

    def _measured_names(self):
        return list(dict.fromkeys(m["name"] for m in self.session.measured))

    def _project_replaced(self):
        if self.is_running():
            self._worker.cancel()
        self.plots.selected = 0
        self.plots.set_specs(list(self.session.project.plots or []))
        self.plots.set_data(self.session.results, self.session.measured)
        self._stale = True
        self.refresh_model()
        self.browser.set_plot(self.plots.selected, self.plots.current())
        name = os.path.basename(self.session.project.path) if self.session.project.path else "Untitled"
        self.setWindowTitle(f"Simulator — {name}")

    def _results_changed(self):
        self.browser.set_measured(self._measured_names())
        self.browser.set_plot(self.plots.selected, self.plots.current())
        if not self.browser.names and self.session.last_result is not None:
            self.browser.set_names(self.session.last_result.names, self._measured_names())
        self.plots.set_data(self.session.results, self.session.measured)

    def _plot_selected(self, i):
        self.browser.set_plot(i, self.plots.current())

    def _specs_changed(self):
        self.session.project.plots = copy.deepcopy(self.plots.specs)
        self.session.mark_dirty()
        self.browser.set_plot(self.plots.selected, self.plots.current())

    def changeEvent(self, ev):
        if ev.type() == QEvent.ActivationChange and self.isActiveWindow() and self._stale:
            QTimer.singleShot(0, self._refresh_if_stale)
        super().changeEvent(ev)

    # ---------------------------------------------------------------- running
    def is_running(self) -> bool:
        return self._worker is not None

    def _compile_for_run(self):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if self._stale:
                return self.refresh_model(show_error=True)
            try:
                return self.session.compile()
            except Exception as err:
                self._compile_failed(err, True)
                return None
        finally:
            QApplication.restoreOverrideCursor()

    def run(self):
        """Simulate the model with the current settings in a background thread."""
        if self.is_running():
            return
        cm = self._compile_for_run()
        if cm is None:
            return
        settings = self.session.settings()
        keep = self.act_keep.isChecked()
        pvals = dict(cm.param_values_default)

        def job(progress, cancelled):
            return simulate(cm, settings, None, progress, cancelled)

        def done(r):
            self._finish()
            r.param_values = pvals
            r.label = self._run_label(pvals, keep)
            self.session.add_result(r, keep_previous=keep)
            self.statusBar().showMessage(
                f"{r.label}: simulated {fmt(r.t[-1] - r.t[0])} s in {r.elapsed:.2f} s "
                f"({len(r.t)} points, {METHODS.get(str(settings.get('method')), settings.get('method'))})", 10000)
            if self._rerun_pending:
                self._rerun_pending = False
                QTimer.singleShot(0, self.run)

        self._start("Simulating…", "run")
        self._worker = run_in_thread(self, job, on_done=done, on_error=self._job_failed,
                                     on_progress=self._on_progress)

    def _run_label(self, pvals, keep):
        """'run N', plus the parameters that differ from the previous run when overlaying."""
        prev = self.session.last_result if keep else None
        n = (len(self.session.results) + 1) if keep else 1
        while keep and any(r.label.split(" (")[0] == f"run {n}" for r in self.session.results):
            n += 1
        label = f"run {n}"
        old = getattr(prev, "param_values", None) if prev is not None else None
        if old:
            diff = [k for k, v in pvals.items() if k in old and not np.isclose(v, old[k], rtol=1e-12, atol=0)]
            if 0 < len(diff) <= 3:
                label += " (" + ", ".join(f"{k}={fmt(pvals[k])}" for k in diff) + ")"
        return label

    def stop(self):
        if self._worker is not None:
            self._worker.cancel()
            self.statusBar().showMessage("Stopping…")

    def _start(self, text, kind):
        self._job_kind = kind
        self.statusBar().showMessage(text)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self._elapsed.start()
        self._tick.start()
        self._update_elapsed()
        for a in (self.act_run, self.act_sweep, self.act_props):
            a.setEnabled(False)
        self.act_stop.setEnabled(True)

    def _finish(self):
        self._worker = None
        self._tick.stop()
        self._update_elapsed()
        self.progress.setVisible(False)
        for a in (self.act_run, self.act_sweep, self.act_props):
            a.setEnabled(True)
        self.act_stop.setEnabled(False)

    def _job_failed(self, msg):
        kind = self._job_kind
        self._finish()
        self._rerun_pending = False
        if msg == "cancelled":
            self.statusBar().showMessage("Simulation stopped." if kind == "run" else "Sweep stopped.", 8000)
            return
        self._last_error = msg
        self.statusBar().showMessage(f"{'Simulation' if kind == 'run' else 'Sweep'} failed: {msg.splitlines()[0]}", 15000)
        _message(self, "Simulation failed", msg, QMessageBox.Critical)

    def _on_progress(self, f):
        self.progress.setValue(int(1000 * max(0.0, min(1.0, f))))

    def _update_elapsed(self):
        if self._elapsed.isValid():
            self.elapsed_label.setText(f"Elapsed: {self._elapsed.elapsed() / 1000:.1f} s")

    def wait(self, timeout_ms=60000):
        """Block (processing events) until the running job is finished. For scripts/tests."""
        t = QElapsedTimer()
        t.start()
        while self.is_running() and t.elapsed() < timeout_ms:
            QApplication.processEvents()
            if self._worker is not None:
                self._worker.wait(10)
        QApplication.processEvents()
        return not self.is_running()

    # ---------------------------------------------------------------- dialogs
    def run_properties(self):
        cm = self.session.compiled_model
        dlg = RunPropertiesDialog(self.session.settings(), bool(cm and cm.dblocks), self)
        if dlg.exec() == QDialog.Accepted:
            self.session.set_settings(dlg.values())

    def _param_edited(self, key, text):
        try:
            self.session.set_parameter(key, text)
        except (KeyError, ValueError) as err:
            _message(self, "Parameter", f"Cannot set {key}: {err}")
            return
        self.statusBar().showMessage(f"{key} = {text}", 5000)
        if self.params.rerun.isChecked():
            if self.is_running():
                self._rerun_pending = True
            else:
                QTimer.singleShot(0, self.run)

    def parameter_sweep(self):
        cm = self._compile_for_run()
        if cm is None:
            return
        dlg = SweepDialog(self.session.parameter_list(), self)
        if dlg.exec() != QDialog.Accepted:
            return
        self.start_sweep(dlg.key(), dlg.sweep_values(), dlg.keep.isChecked())

    def start_sweep(self, key, values, keep=False):
        if self.is_running():
            return
        cm = self._compile_for_run()
        if cm is None:
            return
        settings = self.session.settings()
        values = [float(v) for v in values]

        def job(progress, cancelled):
            def prog(f):
                if cancelled():
                    raise SimulationCancelled()
                progress(f)
            return sweep_parameter(cm, settings, key, values, progress=prog, cancel=cancelled)

        def done(results):
            self._finish()
            for i, r in enumerate(results):
                self.session.add_result(r, keep_previous=keep or i > 0)
            self.statusBar().showMessage(f"Sweep of {key}: {len(results)} runs", 10000)

        self._start(f"Sweeping {key} over {len(values)} values…", "sweep")
        self._worker = run_in_thread(self, job, on_done=done, on_error=self._job_failed,
                                     on_progress=self._on_progress)

    def curve_fitting(self):
        if self._fit_dialog is None:
            self._fit_dialog = FitDialog(self.session, self, self)
        else:
            self._fit_dialog.reload()
        self._fit_dialog.show()
        self._fit_dialog.raise_()
        return self._fit_dialog

    def import_measured(self, path=None):
        dlg = ImportDataDialog(self.session, path, self)
        if dlg.exec() == QDialog.Accepted and dlg.added and dlg.show_in_plot.isChecked():
            ys = list(self.plots.current()["ys"]) + [MEAS_PREFIX + n for n in dlg.added]
            self.plots.set_variables(self.plots.selected, ys)

    def plot_properties(self, i):
        self.plots.select(i)
        dlg = PlotPropertiesDialog(self.plots.specs[i], self._measured_names(), self)
        if dlg.exec() == QDialog.Accepted:
            self.plots.update_spec(i, dlg.values())

    def _toggle_cursor(self, on):
        self.plots.cursor_enabled = bool(on)
        if not on:
            self.plots.set_cursor(None)

    def open_animation(self):
        from .animation import AnimationWindow
        if self._anim is None:
            self._anim = AnimationWindow(self.session, self)
        self._anim.show()
        self._anim.raise_()
        return self._anim

    # ---------------------------------------------------------------- export
    def plotted_variables(self):
        out = []
        for s in self.plots.specs:
            for n in [s["x"]] + s["ys"]:
                if n != TIME and not n.startswith(MEAS_PREFIX) and n not in out:
                    out.append(n)
        return out

    def export_data(self):
        r = self.session.last_result
        if r is None:
            _message(self, "Export Data", "There is no simulation result yet: press Run first.",
                     QMessageBox.Information)
            return
        dlg = ExportDataDialog(r.names, [n for n in self.plotted_variables() if n in r], self)
        if dlg.exec() != QDialog.Accepted:
            return
        names = dlg.selected()
        if not names:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export data", "simulation.csv", "CSV files (*.csv)")
        if path:
            try:
                self.export_csv(path, names)
            except (OSError, ValueError) as err:
                _message(self, "Export Data", f"Could not save {path}:\n{err}")

    def export_csv(self, path, names=None):
        r = self.session.last_result
        if r is None:
            raise ValueError("no simulation result")
        names = [n for n in (names or self.plotted_variables() or r.names) if n in r.data]
        r.to_csv(path, names)
        self.statusBar().showMessage(f"Saved {len(names)} variables to {path}", 8000)
        return path

    def export_figure_dialog(self):
        w, h = self.plots.figure.get_size_inches()
        dlg = ExportFigureDialog((round(w * 2.54, 1), round(h * 2.54, 1)), self)
        if dlg.exec() != QDialog.Accepted:
            return
        o = dlg.options()
        ext = o["format"]
        path, _ = QFileDialog.getSaveFileName(self, "Export figure", f"plot.{ext}",
                                              f"{ext.upper()} files (*.{ext})")
        if path:
            if not path.lower().endswith("." + ext):
                path += "." + ext
            try:
                self.export_figure(path, o["width_cm"], o["height_cm"], o["dpi"], o["font_size"],
                                   o["line_scale"])
            except (OSError, ValueError, RuntimeError) as err:
                _message(self, "Export Figure", f"Could not save {path}:\n{err}")

    def export_figure(self, path, width_cm=30.0, height_cm=15.0, dpi=150, font_size=16.0, line_scale=1.5):
        """Render the current plots into a file (format from the extension)."""
        fig = Figure(figsize=(width_cm / 2.54, height_cm / 2.54), dpi=dpi, layout="constrained")
        draw_plots(fig, self.plots.specs, self.session.results, self.session.measured, selected=None,
                   font_size=font_size, line_scale=line_scale, hint=False)
        fig.savefig(path, dpi=dpi, facecolor="white")
        self.statusBar().showMessage(f"Figure saved to {path}", 8000)
        return path

    # ---------------------------------------------------------------- close
    def closeEvent(self, ev):
        if self._worker is not None:
            self._worker.cancel()
            self._worker.wait(3000)
        if self._fit_dialog is not None:
            self._fit_dialog.close()
        super().closeEvent(ev)
