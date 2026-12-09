"""Linear analysis and control design windows.

* :class:`LinearizationDialog` - 20-sim style *Model Linearization*: choose
  inputs/outputs and operating point, then inspect the transfer functions,
  state space, Bode, pole-zero / root locus (with gain probe), step and Nyquist.
* :class:`ControlDesignDialog` - pole placement, LQR (Bryson's rule),
  Luenberger observer and discrete design for a state-space model.
* :class:`DiscretizeDialog` - s -> z conversion of a transfer function.

Root locus convention (as in 20-sim): the locus of H shows the closed-loop
poles of k*H/(1 + k*H) for k >= 0.
"""
from __future__ import annotations

import os
import re
import tempfile

import control as ct
import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QFontDatabase, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit,
    QPushButton, QRadioButton, QSlider, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QTextBrowser, QVBoxLayout, QWidget,
)

from ..core import linear as L
from ..core import matlab as mlab
from ..core import model as mdl
from ..core.compiler import compile_project
from . import linplots as lp
from .linplots import PlotPanel
from .workers import run_in_thread

# ============================================================================ helpers


def mono_font(size=None) -> QFont:
    f = QFontDatabase.systemFont(QFontDatabase.FixedFont)
    if size:
        f.setPointSizeF(size)
    return f


def fmt_num(v, digits=10) -> str:
    v = float(v)
    if v == 0:
        return "0"
    return f"{v:.{digits}g}"


def fmt_vec(v, digits=10) -> str:
    """MATLAB style row vector: ``[1 -0.5]``."""
    return "[" + " ".join(fmt_num(x, digits) for x in np.atleast_1d(v)) + "]"


def fmt_complex(z, digits=5) -> str:
    z = complex(z)
    if abs(z.imag) < 1e-12 * max(1.0, abs(z.real)):
        return f"{z.real:.{digits}g}"
    sign = "+" if z.imag >= 0 else "-"
    return f"{z.real:.{digits}g} {sign} {abs(z.imag):.{digits}g}j"


def fmt_clist(zs, digits=5) -> str:
    zs = list(zs)
    if not zs:
        return "(none)"
    return ",  ".join(fmt_complex(z, digits) for z in sort_roots(zs))


def sort_roots(zs):
    return sorted(zs, key=lambda z: (round(-np.real(z), 9), -np.imag(z)))


def clean_poly(c, rtol=1e-9):
    c = np.atleast_1d(np.asarray(c, dtype=float)).copy()
    big = np.abs(c).max(initial=0.0)
    if big == 0:
        return np.array([0.0])
    c[np.abs(c) <= rtol * big] = 0.0
    c = np.trim_zeros(c, "f")
    return c if len(c) else np.array([0.0])


def clean_tf(sys):
    """Remove numerically zero leading coefficients (spurious zeros at ~1e16)
    and normalise the denominator to a monic polynomial."""
    num, den = L.tf_coeffs(sys)
    num, den = clean_poly(num), clean_poly(den)
    if den[0] != 0 and den[0] != 1:
        num, den = num / den[0], den / den[0]
    return ct.tf(num, den, sys.dt) if sys.dt else ct.tf(num, den)


def tf_parts(sys):
    num, den = L.tf_coeffs(sys)
    return np.asarray(num, float), np.asarray(den, float)


def closed_loop(num, den, k):
    """k*H/(1+k*H) for H = num/den (unity negative feedback)."""
    n = len(den)
    numk = np.concatenate([np.zeros(max(0, n - len(num))), k * np.asarray(num, float)])
    denk = np.polyadd(den, numk)
    return clean_poly(k * np.asarray(num, float)), clean_poly(denk)


def rlocus_data(sys, npts=500):
    """Root locus (k >= 0) like ``linear.root_locus`` but with extra samples
    around the break-away/break-in gains so branches meet cleanly on the axis."""
    ks0, _br = L.root_locus(sys, npts=npts)
    num, den = tf_parts(sys)
    extra = []
    # break points: d/ds (den/num) = 0  <=>  num*den' - den*num' = 0
    cand = np.polysub(np.polymul(num, np.polyder(den)), np.polymul(den, np.polyder(num)))
    cand = clean_poly(cand)
    if len(cand) > 1:
        for sb in np.roots(cand):
            nv = np.polyval(num, sb)
            if abs(nv) == 0:
                continue
            kb = -np.polyval(den, sb) / nv
            if abs(np.imag(kb)) < 1e-6 * max(1.0, abs(kb)) and np.real(kb) > 0:
                kb = float(np.real(kb))
                extra += list(kb * (1 + np.concatenate([-np.logspace(-8, -0.3, 40),
                                                        [0.0], np.logspace(-8, -0.3, 40)])))
    ks = np.unique(np.concatenate([ks0, np.asarray(extra, float)]))
    ks = ks[(ks >= 0) & (ks <= ks0[-1])]
    nd = len(den) - 1
    branches = np.full((len(ks), nd), np.nan + 0j)
    prev = None
    for i, k in enumerate(ks):
        poly = clean_poly(np.polyadd(den, k * np.asarray(num)), 1e-14)
        r = np.roots(poly) if len(poly) > 1 else np.array([])
        r = np.concatenate([r, np.full(nd - len(r), np.nan + 0j)])
        if prev is not None:
            order, avail = [], list(range(nd))
            for pv in prev:
                j = min(avail, key=lambda a: abs(r[a] - pv) if np.isfinite(r[a]) and np.isfinite(pv)
                        else np.inf)
                order.append(j)
                avail.remove(j)
            r = r[order]
        branches[i] = r
        prev = r
    return ks, branches


def dc_gain(num, den):
    n0, d0 = np.polyval(num, 0.0), np.polyval(den, 0.0)
    if abs(d0) < 1e-14 * max(1.0, np.abs(den).max()):
        return np.inf if abs(n0) > 0 else np.nan
    return n0 / d0


_ALLOWED = {"pi": np.pi, "sqrt": np.sqrt, "exp": np.exp, "log": np.log, "log10": np.log10,
            "sin": np.sin, "cos": np.cos, "tan": np.tan, "abs": abs, "e": np.e, "inf": np.inf,
            "j": 1j, "i": 1j}


def _eval_elem(tok: str, allow_complex=False):
    t = tok.strip()
    if not t:
        raise ValueError("empty element")
    t = re.sub(r"(\d)\s*[ij]\b", r"\1j", t)     # 2i, 3j -> 3j
    t = t.replace("^", "**")
    if not re.fullmatch(r"[0-9eEjJ.+\-*/() a-z_]*", t):
        raise ValueError(f"cannot read '{tok}'")
    try:
        v = eval(t, {"__builtins__": {}}, _ALLOWED)  # noqa: S307 - restricted namespace
    except Exception:
        raise ValueError(f"cannot read '{tok}'") from None
    v = complex(v)
    if not allow_complex:
        if abs(v.imag) > 0:
            raise ValueError(f"complex value '{tok}' not allowed here")
        return v.real
    return v


def _split_elems(row: str):
    """Split a MATLAB matrix row: commas or whitespace (``1 -2`` is two elements,
    ``1 - 2`` and ``1-2`` are one)."""
    row = row.strip()
    if not row:
        return []
    row = re.sub(r"\s*([*/^])\s*", r"\1", row)
    row = re.sub(r"(?<=[\w.)])\s+([+\-])\s+", r"\1", row)   # binary +/- with spaces both sides
    parts = []
    for chunk in row.split(","):
        parts += [p for p in chunk.split() if p]
    return parts


def parse_matrix(text: str, allow_complex=False) -> np.ndarray:
    """Parse MATLAB matrix syntax: ``[1 2; 3 4]``, ``A = [1, 2
    3, 4];``, a plain number, or empty ``[]`` (-> 0x0)."""
    t = text.strip()
    t = re.sub(r"%[^\n]*", "", t)                       # comments
    t = re.sub(r"^\s*[A-Za-z_]\w*\s*=", "", t).strip()   # leading 'A ='
    t = t.rstrip(";").strip()
    t = t.replace("...\n", " ").replace("...", " ")
    if t.startswith("[") and t.endswith("]"):
        t = t[1:-1]
    elif "[" in t or "]" in t:
        raise ValueError("unbalanced brackets")
    rows = [r for r in re.split(r"[;\n]", t) if r.strip()]
    if not rows:
        return np.zeros((0, 0))
    data = [[_eval_elem(e, allow_complex) for e in _split_elems(r)] for r in rows]
    data = [r for r in data if r]
    widths = {len(r) for r in data}
    if len(widths) != 1:
        raise ValueError("rows have different lengths")
    return np.array(data, dtype=complex if allow_complex else float)


def parse_vector(text: str) -> np.ndarray:
    M = parse_matrix(text)
    if M.size == 0:
        raise ValueError("empty vector")
    if min(M.shape) != 1:
        raise ValueError("expected a vector")
    return M.ravel()


def parse_poles(text: str) -> np.ndarray:
    """Pole list: ``-2+1j, -2-1j, -5`` or ``[-2+1j -2-1j -5]``; ``1i`` and ``±``
    are accepted.  Complex poles must come in conjugate pairs."""
    t = text.strip().replace("±", "+/-")
    t = t.strip("[]() ")
    if not t:
        raise ValueError("no poles given")
    pieces = re.split(r"[,;\n]", t) if re.search(r"[,;\n]", t) else _split_elems(t)
    poles = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if "+/-" in piece:
            a, b = piece.split("+/-", 1)
            re_ = _eval_elem(a or "0")
            im = _eval_elem(b, allow_complex=True)
            im = im.imag if im.imag else im.real
            poles += [complex(re_, im), complex(re_, -im)]
        else:
            poles.append(_eval_elem(piece.replace(" ", ""), allow_complex=True))
    p = np.array(poles, dtype=complex)
    cp = p[np.abs(p.imag) > 1e-12]
    for z in cp:
        if not np.any(np.abs(cp - np.conj(z)) < 1e-9 * max(1.0, abs(z))):
            raise ValueError(f"complex pole {fmt_complex(z)} needs its conjugate")
    return p if len(cp) else p.real


def pole_info(p) -> str:
    p = complex(p)
    wn = abs(p)
    if abs(p.imag) < 1e-12 * max(1.0, wn):
        if p.real < 0:
            return f"real pole at {p.real:.4g}  (τ = {1 / -p.real:.4g} s)"
        return f"real pole at {p.real:.4g}" + ("  (unstable)" if p.real > 0 else "  (integrator)")
    zeta = -p.real / wn
    return f"ζ = {zeta:.3f},  ωn = {wn:.4g} rad/s  (fn = {wn / 2 / np.pi:.4g} Hz)"


def dominant(poles):
    poles = [complex(p) for p in poles if np.isfinite(p)]
    if not poles:
        return None
    return max(poles, key=lambda z: (z.real, abs(z.imag)))


def rank_verdict(kind: str, r: int, n: int) -> tuple[str, bool]:
    if n == 0:
        return f"{kind}: no states", True
    if kind == "Controllability":
        if r == n:
            return (f"Controllable (rank {r} of {n}): the inputs can steer every state, "
                    "so all closed-loop poles can be placed."), True
        return (f"NOT controllable (rank {r} of {n}): {n - r} mode(s) cannot be influenced by "
                "the inputs; feedback cannot move those poles."), False
    if r == n:
        return (f"Observable (rank {r} of {n}): every state can be reconstructed from the "
                "outputs, so an observer can be designed."), True
    return (f"NOT observable (rank {r} of {n}): {n - r} mode(s) are invisible in the outputs; "
            "an observer cannot estimate them."), False


def matrix_block(M, digits=10) -> str:
    """Multi-line MATLAB matrix with aligned columns (readable in an editor)."""
    M = np.atleast_2d(np.asarray(M, float))
    if M.size == 0:
        return "[]"
    if M.shape[1] == 1:
        return "[" + "; ".join(fmt_num(v, digits) for v in M[:, 0]) + "]"
    cells = [[fmt_num(v, digits) for v in row] for row in M]
    w = [max(len(r[j]) for r in cells) for j in range(M.shape[1])]
    rows = ["  ".join(c.rjust(w[j]) for j, c in enumerate(r)) for r in cells]
    return "[" + ";\n ".join(rows) + "]"


def _btn(text, slot=None, tip=None):
    b = QPushButton(text)
    if slot:
        # drop clicked(bool): slots such as do_place(poles=None) must not receive it
        b.clicked.connect(lambda _checked=False: slot())
    if tip:
        b.setToolTip(tip)
    b.setAutoDefault(False)
    return b


def _hline():
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setFrameShadow(QFrame.Sunken)
    return f


def _place_pos(project: mdl.Project, dy=110.0):
    comps = list(project.main.components.values())
    if not comps:
        return (100.0, 100.0)
    xs = [c.pos[0] for c in comps]
    ys = [c.pos[1] for c in comps]
    return (float(min(xs)), float(max(ys) + dy))


class CheckList(QWidget):
    """Searchable list with check boxes (multi-select)."""

    changed = Signal()

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        head = QHBoxLayout()
        self.title = QLabel(f"<b>{title}</b>")
        self.count = QLabel("")
        self.count.setStyleSheet("color: gray;")
        head.addWidget(self.title)
        head.addStretch(1)
        head.addWidget(self.count)
        lay.addLayout(head)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("search…")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._apply_filter)
        lay.addWidget(self.filter)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.itemChanged.connect(self._on_change)
        self.list.itemDoubleClicked.connect(self._toggle)
        lay.addWidget(self.list, 1)

    def _toggle(self, item):
        item.setCheckState(Qt.Unchecked if item.checkState() == Qt.Checked else Qt.Checked)

    def set_names(self, names, checked=()):
        keep = set(checked)
        with QSignalBlocker(self.list):
            self.list.clear()
            for n in names:
                it = QListWidgetItem(n)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if n in keep else Qt.Unchecked)
                self.list.addItem(it)
        self._apply_filter(self.filter.text())
        self._on_change()

    def names(self):
        return [self.list.item(i).text() for i in range(self.list.count())]

    def checked(self):
        return [self.list.item(i).text() for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]

    def set_checked(self, names):
        names = set(names)
        with QSignalBlocker(self.list):
            for i in range(self.list.count()):
                it = self.list.item(i)
                it.setCheckState(Qt.Checked if it.text() in names else Qt.Unchecked)
        self._on_change()

    def _apply_filter(self, text):
        t = text.strip().lower()
        for i in range(self.list.count()):
            it = self.list.item(i)
            it.setHidden(bool(t) and t not in it.text().lower())

    def _on_change(self, *_):
        n = len(self.checked())
        self.count.setText(f"{n} selected" if n else "none selected")
        self.changed.emit()


class MatrixTable(QTableWidget):
    """Read-only numeric matrix with row/column names."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setFont(mono_font())
        self.verticalHeader().setDefaultSectionSize(22)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.horizontalHeader().setMinimumSectionSize(64)
        self.setAlternatingRowColors(True)

    def set_matrix(self, M, rows, cols, digits=6):
        M = np.atleast_2d(np.asarray(M, float))
        r, c = M.shape if M.size else (len(rows), len(cols))
        self.setRowCount(r)
        self.setColumnCount(c)
        self.setVerticalHeaderLabels(list(rows)[:r])
        self.setHorizontalHeaderLabels(list(cols)[:c])
        for i in range(r):
            for j in range(c):
                v = M[i, j] if M.size else 0.0
                it = QTableWidgetItem(fmt_num(v, digits))
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if v == 0:
                    it.setForeground(Qt.gray)
                self.setItem(i, j, it)
        self.resizeColumnsToContents()
        h = self.horizontalHeader().height() + sum(self.rowHeight(i) for i in range(r)) + 2 * self.frameWidth()
        self.setFixedHeight(int(min(max(h, 40), 280)))


def _gain_slider_k(v: int, kmax: float) -> float:
    if v <= 0:
        return 0.0
    kmin = kmax * 1e-5
    return float(kmin * (kmax / kmin) ** (v / 1000.0))


def _gain_slider_pos(k: float, kmax: float) -> int:
    if k <= 0:
        return 0
    kmin = kmax * 1e-5
    v = 1000.0 * np.log(k / kmin) / np.log(kmax / kmin)
    return int(np.clip(round(v), 1, 1000))


# ============================================================================ linearization


class LinearizationDialog(QDialog):
    """Model linearization window (non-modal)."""

    linearized = Signal(object)     # LinearModel

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.lm: L.LinearModel | None = None
        self.k = 1.0
        self._kmax = 100.0
        self._locus = None              # (ks, branches) for the current pair
        self._tfcache = {}
        self._probe_point = None
        self._matlab_worker = None
        self._children = []
        self.setWindowTitle("Model Linearization")
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        self.setModal(False)
        self.resize(1200, 800)
        self._build()
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(400)
        self._refresh_timer.timeout.connect(self.refresh_names)
        session.projectChanged.connect(self._refresh_timer.start)
        session.projectReplaced.connect(self._on_replaced)
        session.resultsChanged.connect(self._update_op_controls)
        self.refresh_names()
        self._update_op_controls()
        self._show_empty()

    # ------------------------------------------------------------------ layout
    def _build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split)

        # left: setup
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 4, 0)
        self.in_list = CheckList("Inputs (sources)")
        self.out_list = CheckList("Outputs")
        ll.addWidget(self.in_list, 2)
        ll.addWidget(self.out_list, 3)
        opbox = QGroupBox("Operating point")
        og = QGridLayout(opbox)
        self.op_initial = QRadioButton("Initial state at t_start")
        self.op_result = QRadioButton("Last simulation result at time:")
        self.op_initial.setChecked(True)
        self.op_time = QDoubleSpinBox()
        self.op_time.setDecimals(6)
        self.op_time.setSuffix(" s")
        self.op_time.setRange(0, 1e9)
        og.addWidget(self.op_initial, 0, 0, 1, 2)
        og.addWidget(self.op_result, 1, 0, 1, 2)
        og.addWidget(QLabel("t ="), 2, 0, Qt.AlignRight)
        og.addWidget(self.op_time, 2, 1)
        og.setColumnStretch(1, 1)
        ll.addWidget(opbox)
        self.lin_btn = QPushButton("Linearize")
        self.lin_btn.setDefault(True)
        self.lin_btn.setMinimumHeight(30)
        self.lin_btn.clicked.connect(self.linearize)
        ll.addWidget(self.lin_btn)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ll.addWidget(self.status)
        left.setMinimumWidth(250)
        split.addWidget(left)

        # right: results
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(4, 0, 0, 0)
        head = QHBoxLayout()
        head.addWidget(QLabel("Transfer function:"))
        self.pair_combo = QComboBox()
        self.pair_combo.setMinimumWidth(220)
        self.pair_combo.currentIndexChanged.connect(self._pair_changed)
        head.addWidget(self.pair_combo, 1)
        self.minimal = QCheckBox("Minimal realisation")
        self.minimal.setChecked(True)
        self.minimal.setToolTip("Cancel pole/zero pairs (uncontrollable or unobservable modes)")
        self.minimal.toggled.connect(self._minimal_toggled)
        head.addWidget(self.minimal)
        head.addSpacing(12)
        head.addWidget(QLabel("Loop gain k:"))
        self.k_edit = QLineEdit("1")
        self.k_edit.setFixedWidth(90)
        self.k_edit.setToolTip("Gain of the unity-feedback loop k·H/(1+k·H)")
        self.k_edit.editingFinished.connect(self._k_edited)
        head.addWidget(self.k_edit)
        self.k_slider = QSlider(Qt.Horizontal)
        self.k_slider.setRange(0, 1000)
        self.k_slider.setMinimumWidth(160)
        self.k_slider.valueChanged.connect(self._k_slid)
        head.addWidget(self.k_slider)
        rl.addLayout(head)

        self.tabs = QTabWidget()
        rl.addWidget(self.tabs, 1)
        self._build_tf_tab()
        self._build_ss_tab()
        self._build_bode_tab()
        self._build_rl_tab()
        self._build_step_tab()
        self._build_nyquist_tab()
        self._build_matlab_tab()
        self._build_symbolic_tab()
        self.tabs.currentChanged.connect(lambda *_: self._draw_current())

        btns = QHBoxLayout()
        self.b_copy = _btn("Copy", self.copy_text, "Copy the transfer functions and matrices as text")
        self.b_export = _btn("Export .m…", lambda: self.export_matlab(), "Save a MATLAB script")
        self.b_open = _btn("Open in MATLAB", self.open_in_matlab)
        self.b_run = _btn("Run in MATLAB", self.run_in_matlab, "Run the script in MATLAB (batch)")
        self.b_insert = _btn("Insert as Block", self.insert_block,
                             "TransferFunction (SISO) or StateSpace block in the main diagram")
        self.b_disc = _btn("Discretize…", self.open_discretize, "s → z conversion of the selected TF")
        self.b_design = _btn("Control Design…", self.open_control_design,
                             "Pole placement / LQR / observer for this state-space model")
        for b in (self.b_copy, self.b_export, self.b_open, self.b_run):
            btns.addWidget(b)
        btns.addStretch(1)
        for b in (self.b_insert, self.b_disc, self.b_design):
            btns.addWidget(b)
        rl.addLayout(btns)
        if mlab.find_matlab() is None:
            for b in (self.b_open, self.b_run):
                b.setEnabled(False)
                b.setToolTip("MATLAB was not found on this computer")
        self._result_buttons = [self.b_copy, self.b_export, self.b_insert, self.b_disc, self.b_design]
        self._matlab_buttons = [self.b_open, self.b_run]
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([280, 920])

    def _build_tf_tab(self):
        self.tf_view = QTextBrowser()
        self.tf_view.setOpenLinks(False)
        self.tabs.addTab(self.tf_view, "Transfer function")

    def _build_ss_tab(self):
        w = QWidget()
        g = QGridLayout(w)
        self.mA, self.mB, self.mC, self.mD = (MatrixTable() for _ in range(4))
        g.addWidget(QLabel("<b>A</b>  (ẋ = A x + B u)"), 0, 0)
        g.addWidget(QLabel("<b>B</b>"), 0, 1)
        g.addWidget(self.mA, 1, 0)
        g.addWidget(self.mB, 1, 1)
        g.addWidget(QLabel("<b>C</b>  (y = C x + D u)"), 2, 0)
        g.addWidget(QLabel("<b>D</b>"), 2, 1)
        g.addWidget(self.mC, 3, 0)
        g.addWidget(self.mD, 3, 1)
        g.setColumnStretch(0, 3)
        g.setColumnStretch(1, 2)
        g.addWidget(_hline(), 4, 0, 1, 2)
        self.ss_info = QTextBrowser()
        g.addWidget(self.ss_info, 5, 0, 1, 2)
        g.setRowStretch(5, 1)
        self.tabs.addTab(w, "State space")

    def _build_bode_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        opts = QHBoxLayout()
        self.bode_hz = QCheckBox("Frequency in Hz")
        self.bode_k = QCheckBox("Include loop gain k (open loop k·H)")
        self.bode_margins = QCheckBox("Show margins")
        self.bode_margins.setChecked(True)
        for c in (self.bode_hz, self.bode_k, self.bode_margins):
            c.toggled.connect(lambda *_: self.draw_bode())
            opts.addWidget(c)
        opts.addStretch(1)
        v.addLayout(opts)
        self.bode_plot = PlotPanel()
        v.addWidget(self.bode_plot, 1)
        self.tabs.addTab(w, "Bode")

    def _build_rl_tab(self):
        w = QWidget()
        h = QHBoxLayout(w)
        left = QVBoxLayout()
        opts = QHBoxLayout()
        self.rl_show = QCheckBox("Show root locus")
        self.rl_show.setChecked(True)
        self.rl_show.toggled.connect(lambda *_: self.draw_rlocus())
        opts.addWidget(self.rl_show)
        hint = QLabel("Click (or double-click) on the plot to read the gain k at that point.")
        hint.setStyleSheet("color: gray;")
        opts.addWidget(hint)
        opts.addStretch(1)
        left.addLayout(opts)
        self.rl_plot = PlotPanel()
        self.rl_plot.canvas.mpl_connect("button_press_event", self._rl_click)
        left.addWidget(self.rl_plot, 1)
        h.addLayout(left, 1)
        self.rl_info = QTextBrowser()
        self.rl_info.setMinimumWidth(250)
        self.rl_info.setMaximumWidth(330)
        h.addWidget(self.rl_info)
        self.tabs.addTab(w, "Pole-zero / Root locus")
        self._rl_artists = {}

    def _build_step_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        opts = QHBoxLayout()
        self.st_open = QCheckBox("Open loop H")
        self.st_open.setChecked(True)
        self.st_closed = QCheckBox("Closed loop k·H/(1+k·H)")
        self.st_closed.setChecked(True)
        self.st_step = QRadioButton("Step")
        self.st_ramp = QRadioButton("Ramp")
        self.st_step.setChecked(True)
        grp = QButtonGroup(w)
        grp.addButton(self.st_step)
        grp.addButton(self.st_ramp)
        self.st_tend = QLineEdit()
        self.st_tend.setPlaceholderText("auto")
        self.st_tend.setFixedWidth(80)
        self.st_tend.editingFinished.connect(lambda: self.draw_step())
        for c in (self.st_open, self.st_closed, self.st_step, self.st_ramp):
            c.toggled.connect(lambda *_: self.draw_step())
        opts.addWidget(self.st_open)
        opts.addWidget(self.st_closed)
        opts.addSpacing(16)
        opts.addWidget(QLabel("Input:"))
        opts.addWidget(self.st_step)
        opts.addWidget(self.st_ramp)
        opts.addSpacing(16)
        opts.addWidget(QLabel("t end [s]:"))
        opts.addWidget(self.st_tend)
        opts.addStretch(1)
        v.addLayout(opts)
        self.step_plot = PlotPanel()
        v.addWidget(self.step_plot, 1)
        self.step_table = QTableWidget(0, 6)
        self.step_table.setHorizontalHeaderLabels(
            ["", "Rise time [s]", "Overshoot [%]", "Settling time (2%) [s]", "Peak", "Final value"])
        self.step_table.verticalHeader().setVisible(False)
        self.step_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.step_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.step_table.setMaximumHeight(92)
        v.addWidget(self.step_table)
        self.tabs.addTab(w, "Step response")

    def _build_nyquist_tab(self):
        self.nyq_plot = PlotPanel()
        self.tabs.addTab(self.nyq_plot, "Nyquist")

    def _build_matlab_tab(self):
        self.matlab_out = QPlainTextEdit()
        self.matlab_out.setReadOnly(True)
        self.matlab_out.setFont(mono_font())
        self.matlab_out.setPlaceholderText("Output of 'Run in MATLAB' appears here.")
        self.tabs.addTab(self.matlab_out, "MATLAB")

    def _build_symbolic_tab(self):
        from .latexview import LatexView
        self.sym_view = LatexView()
        self.sym_view.set_message("Linearize the model to see its transfer functions in parameter names.")
        self._sym_key = None
        self._sym_worker = None
        self.tabs.addTab(self.sym_view, "Symbolic TF (LaTeX)")

    def fill_symbolic(self):
        """Transfer functions in parameter names (computed in the background)."""
        lm = self.lm
        if lm is None:
            return
        key = (id(lm), tuple(lm.inputs), tuple(lm.outputs))
        if key == self._sym_key:
            return
        self._sym_key = key
        if self.op_result.isChecked() and self.session.last_result is not None:
            note = ("Symbolic transfer functions use the model equations directly (valid for linear "
                    "models); the numeric tabs use the operating point from the simulation.")
        else:
            note = ""
        self.sym_view.set_message("Computing the symbolic transfer functions…")
        try:
            cm = self.session.compile()
        except Exception as err:  # noqa: BLE001
            self.sym_view.set_message(f"The model does not compile: {err}")
            return
        ins, outs = list(lm.inputs), list(lm.outputs)

        def work(_progress, _cancelled):
            from ..core.latex import SymbolicModel
            sm = SymbolicModel(cm)
            res = []
            for o in outs:
                for i in ins:
                    res.append(sm.transfer_function(i, o))
            legend = sm.legend_latex([e for g in res for e in (g.num, g.den)])
            return res, legend

        def done(value, key=key):
            if key != self._sym_key:
                return
            res, legend = value
            items = []
            src = []
            if note:
                items.append(("heading", note))
            for g in res:
                items.append(("heading", f"{g.output}  /  {g.input}"))
                items.append(g.latex())
                src.append(f"% {g.output} / {g.input}\n\\begin{{equation}}\n  {g.latex()}\n\\end{{equation}}")
            self.sym_view.set_content(items, "\n\n".join(src), legend)

        def failed(msg, key=key):
            if key != self._sym_key:
                return
            self.sym_view.set_message(f"No symbolic transfer function: {msg}")

        self._sym_worker = run_in_thread(self, work, done, failed)

    # ------------------------------------------------------------------ model names
    def _on_replaced(self):
        self.lm = None
        self.refresh_names()
        self._update_op_controls()
        self._show_empty()

    def refresh_names(self):
        """Refresh the input/output lists. Compiles quietly (no session messages),
        so editing the model while this window is open does not flood the log."""
        cm = self.session.compiled_model
        if cm is None:
            try:
                cm = compile_project(self.session.project)
            except Exception as err:  # noqa: BLE001
                self._error(f"The model does not compile:\n{err}")
                return
        ins = self.in_list.checked() if self.in_list.names() else cm.source_names[:1]
        outs = self.out_list.checked()
        self.in_list.set_names(cm.source_names, [n for n in ins if n in cm.source_names])
        self.out_list.set_names(cm.obs_names, [n for n in outs if n in cm.obs_names])
        if not cm.source_names:
            self._info("The model has no sources. Add a source (e.g. a voltage source, Se or Step) "
                       "to use as linearization input.")
        else:
            self.status.setText("")

    def _update_op_controls(self):
        r = self.session.last_result
        ok = r is not None and len(r.t) > 0
        self.op_result.setEnabled(ok)
        self.op_time.setEnabled(ok)
        if ok:
            self.op_time.setRange(float(r.t[0]), float(r.t[-1]))
            if self.op_time.value() == 0:
                self.op_time.setValue(float(r.t[-1]))
            self.op_result.setText(f"Last simulation result ({r.label or 'run'}) at:")
        else:
            self.op_initial.setChecked(True)
            self.op_result.setText("Last simulation result (none yet)")

    def set_inputs(self, names):
        self.in_list.set_checked(names)

    def set_outputs(self, names):
        self.out_list.set_checked(names)

    def _error(self, text):
        self.status.setStyleSheet("color: #b00020;")
        self.status.setText(text)

    def _info(self, text):
        self.status.setStyleSheet("color: #444;")
        self.status.setText(text)

    # ------------------------------------------------------------------ linearize
    def linearize(self):
        """Linearize with the selected inputs/outputs; returns the LinearModel or None."""
        ins, outs = self.in_list.checked(), self.out_list.checked()
        if not ins:
            self._error("Select at least one input.")
            return None
        if not outs:
            self._error("Select at least one output.")
            return None
        try:
            cm = self.session.compile()
        except Exception as err:  # noqa: BLE001
            self._error(f"The model does not compile:\n{err}")
            return None
        try:
            if self.op_result.isChecked() and self.session.last_result is not None:
                lm = L.linearize(cm, ins, outs, t_op=self.op_time.value(),
                                 result=self.session.last_result)
            else:
                lm = L.linearize(cm, ins, outs)
        except KeyError as err:
            self._error(f"The last simulation result does not match the model ({err}). "
                        "Run the simulation again or use the initial state.")
            return None
        except Exception as err:  # noqa: BLE001
            self._error(f"Linearization failed:\n{err}")
            return None
        self.set_linear_model(lm)
        self._info(f"Linearized at t = {lm.op_time:g} s: {len(lm.states)} states, "
                   f"{len(lm.inputs)} input(s), {len(lm.outputs)} output(s).")
        self.linearized.emit(lm)
        return lm

    def set_linear_model(self, lm: L.LinearModel):
        self.lm = lm
        self._tfcache.clear()
        with QSignalBlocker(self.pair_combo):
            self.pair_combo.clear()
            for o, on in enumerate(lm.outputs):
                for i, inn in enumerate(lm.inputs):
                    self.pair_combo.addItem(f"{on}  /  {inn}", (o, i))
            self.pair_combo.setCurrentIndex(0)
        for b in self._result_buttons:
            b.setEnabled(True)
        self._pair_changed()
        self.fill_tf_tab()
        self.fill_ss_tab()

    def _show_empty(self):
        self.tf_view.setHtml("<p style='color:gray'>Select inputs and outputs on the left and press "
                             "<b>Linearize</b>.</p><p style='color:gray'>The root locus follows the "
                             "20-sim convention: it shows the closed-loop poles of k·H/(1+k·H) for "
                             "k ≥ 0.</p>")
        for p in (self.bode_plot, self.rl_plot, self.step_plot, self.nyq_plot):
            p.message("Linearize the model first")
        for b in self._result_buttons:
            b.setEnabled(False)

    # ------------------------------------------------------------------ transfer functions
    def tf(self, out=None, inp=None):
        """Cleaned transfer function (python-control) for an output/input pair
        (default: the selected pair), honouring the minimal-realisation toggle."""
        if self.lm is None:
            return None
        if out is None or inp is None:
            out, inp = self.current_pair()
        key = (out, inp, self.minimal.isChecked())
        if key not in self._tfcache:
            self._tfcache[key] = clean_tf(self.lm.tf(out, inp, minimal=self.minimal.isChecked()))
        return self._tfcache[key]

    def current_pair(self):
        d = self.pair_combo.currentData()
        return d if d is not None else (0, 0)

    def select_pair(self, out: int, inp: int):
        for i in range(self.pair_combo.count()):
            if self.pair_combo.itemData(i) == (out, inp):
                self.pair_combo.setCurrentIndex(i)
                return

    def _minimal_toggled(self, *_):
        if self.lm is None:
            return
        self._pair_changed()
        self.fill_tf_tab()

    def _pair_changed(self, *_):
        if self.lm is None:
            return
        H = self.tf()
        num, den = tf_parts(H)
        self._locus = None
        self._probe_point = None
        if len(den) > 1 and np.any(num != 0):
            try:
                self._locus = rlocus_data(H)
                self._kmax = float(self._locus[0][-1])
            except Exception:  # noqa: BLE001
                self._locus = None
                self._kmax = 100.0
        else:
            self._kmax = 100.0
        self.set_gain(self.k, redraw=False)
        self._draw_current()

    def _tf_text_pair(self, o, i):
        lm = self.lm
        H = self.tf(o, i)
        num, den = tf_parts(H)
        p, z = lp.poles_zeros(num, den)
        g = dc_gain(num, den)
        return H, num, den, p, z, g, f"{lm.outputs[o]} / {lm.inputs[i]}"

    def tf_plain_text(self) -> str:
        if self.lm is None:
            return ""
        lm = self.lm
        out = [f"Linear model (operating point t = {lm.op_time:g} s"
               f"{', minimal realisation' if self.minimal.isChecked() else ''})", ""]
        for o in range(len(lm.outputs)):
            for i in range(len(lm.inputs)):
                H, num, den, p, z, g, name = self._tf_text_pair(o, i)
                out += [f"H(s) = {name} = {L.tf_str(H)}",
                        f"  num = {fmt_vec(num)};",
                        f"  den = {fmt_vec(den)};",
                        f"  poles: {fmt_clist(p, 6)}",
                        f"  zeros: {fmt_clist(z, 6)}",
                        f"  DC gain: {fmt_num(g, 6) if np.isfinite(g) else 'infinite (integrator)'}", ""]
        out += ["States: " + ", ".join(lm.states), "",
                f"A = {L.matlab_matrix(lm.A)};", f"B = {L.matlab_matrix(lm.B)};",
                f"C = {L.matlab_matrix(lm.C)};", f"D = {L.matlab_matrix(lm.D)};"]
        if lm.notes:
            out += ["", "Notes:"] + [f"  - {n}" for n in lm.notes]
        return "\n".join(out) + "\n"

    def fill_tf_tab(self):
        lm = self.lm
        if lm is None:
            return
        css = ("<style>body{font-size:10.5pt} td{padding:1px 6px} .f{font-family:monospace;"
               "font-size:11.5pt} .v{font-family:monospace;color:#1f3f6f} .h{color:#555}"
               " .note{color:#8a5300}</style>")
        html = [css, f"<p class='h'>Operating point t = {lm.op_time:g} s · {len(lm.states)} states "
                f"({', '.join(lm.states)})"
                f"{' · minimal realisation' if self.minimal.isChecked() else ''}</p>"]
        for o in range(len(lm.outputs)):
            for i in range(len(lm.inputs)):
                H, num, den, p, z, g, name = self._tf_text_pair(o, i)
                n_s = L.poly_str(num, "s")
                d_s = L.poly_str(den, "s")
                html.append(f"<h3 style='margin-bottom:2px'>{_esc(name)}</h3>")
                html.append(
                    "<table cellspacing='0'><tr><td rowspan='2' class='f'>H(s) = </td>"
                    f"<td class='f' align='center' style='border-bottom:1px solid black'>{_esc(n_s)}</td>"
                    f"</tr><tr><td class='f' align='center'>{_esc(d_s)}</td></tr></table>")
                gtxt = fmt_num(g, 6) if np.isfinite(g) else "∞ (integrator)"
                html.append(
                    "<table>"
                    f"<tr><td class='h'>num</td><td class='v'>{fmt_vec(num)}</td></tr>"
                    f"<tr><td class='h'>den</td><td class='v'>{fmt_vec(den)}</td></tr>"
                    f"<tr><td class='h'>poles</td><td class='v'>{_esc(fmt_clist(p))}</td></tr>"
                    f"<tr><td class='h'>zeros</td><td class='v'>{_esc(fmt_clist(z))}</td></tr>"
                    f"<tr><td class='h'>DC gain</td><td class='v'>{gtxt}</td></tr></table>")
        if lm.notes:
            html.append("<h4>Notes</h4><ul>" + "".join(f"<li class='note'>{_esc(n)}</li>"
                                                         for n in lm.notes) + "</ul>")
        self.tf_view.setHtml("".join(html))

    def fill_ss_tab(self):
        lm = self.lm
        self.mA.set_matrix(lm.A, lm.states, lm.states)
        self.mB.set_matrix(lm.B, lm.states, lm.inputs)
        self.mC.set_matrix(lm.C, lm.outputs, lm.states)
        self.mD.set_matrix(lm.D, lm.outputs, lm.inputs)
        n = lm.A.shape[0]
        eig = np.linalg.eigvals(lm.A) if n else []
        rc = L.ctrb_rank(lm.A, lm.B) if n else 0
        ro = L.obsv_rank(lm.A, lm.C) if n else 0
        tc, okc = rank_verdict("Controllability", rc, n)
        to, oko = rank_verdict("Observability", ro, n)
        col = lambda ok: "#2e7d32" if ok else "#b00020"  # noqa: E731
        stab = ("stable" if n and np.all(np.real(eig) < -1e-12)
                else "unstable" if n and np.any(np.real(eig) > 1e-12) else "marginally stable")
        self.ss_info.setHtml(
            f"<p><b>Eigenvalues of A</b> ({stab}): <span style='font-family:monospace'>"
            f"{_esc(fmt_clist(eig, 6))}</span></p>"
            f"<p style='color:{col(okc)}'>{_esc(tc)}</p><p style='color:{col(oko)}'>{_esc(to)}</p>")

    # ------------------------------------------------------------------ gain
    def set_gain(self, k: float, redraw=True):
        k = max(0.0, float(k))
        self.k = k
        with QSignalBlocker(self.k_edit):
            self.k_edit.setText(fmt_num(k, 6))
        with QSignalBlocker(self.k_slider):
            self.k_slider.setValue(_gain_slider_pos(k, self._kmax))
        if redraw and self.lm is not None:
            self._update_rl_markers()
            idx = self.tabs.currentIndex()
            if idx == 4:
                self.draw_step()
            elif idx == 2 and self.bode_k.isChecked():
                self.draw_bode()

    def _k_edited(self):
        try:
            k = float(_eval_elem(self.k_edit.text()))
        except ValueError:
            k = float("nan")
        if not np.isfinite(k):
            self.k_edit.setText(fmt_num(self.k, 6))
            return
        self._probe_point = None
        self.set_gain(k)

    def _k_slid(self, v):
        self._probe_point = None
        self.set_gain(_gain_slider_k(v, self._kmax))

    def closed_loop_poles(self, k=None):
        H = self.tf()
        num, den = tf_parts(H)
        _n, d = closed_loop(num, den, self.k if k is None else k)
        return np.roots(d) if len(d) > 1 else np.array([])

    def closed_loop_tf(self, k=None):
        num, den = tf_parts(self.tf())
        n, d = closed_loop(num, den, self.k if k is None else k)
        return ct.tf(n, d)

    def probe(self, s: complex) -> float:
        """Root-locus probe: gain k for the locus point nearest to s (20-sim
        convention), sets it as the loop gain and returns it."""
        H = self.tf()
        s = complex(s)
        target = s
        if self._locus is not None:
            ks, br = self._locus
            ok = np.isfinite(br)
            ax = self.rl_plot.fig.axes[0] if self.rl_plot.fig.axes else None
            sx = sy = 1.0
            if ax is not None:
                x0, x1 = ax.get_xlim()
                y0, y1 = ax.get_ylim()
                sx, sy = max(abs(x1 - x0), 1e-12), max(abs(y1 - y0), 1e-12)
            d = np.where(ok, np.hypot((br.real - s.real) / sx, (br.imag - s.imag) / sy), np.inf)
            i, j = np.unravel_index(np.argmin(d), d.shape)
            target = br[i, j]
            # refine between neighbouring samples
            best = (d[i, j], ks[i], target)
            for i2 in (i - 1, i + 1):
                if 0 <= i2 < len(ks) and np.isfinite(br[i2, j]):
                    a, b = br[i, j], br[i2, j]
                    seg = b - a
                    if abs(seg) == 0:
                        continue
                    t = np.clip(((s - a) * np.conj(seg)).real / abs(seg) ** 2, 0, 1)
                    pt = a + t * seg
                    dd = np.hypot((pt.real - s.real) / sx, (pt.imag - s.imag) / sy)
                    if dd < best[0]:
                        kk = ks[i] + t * (ks[i2] - ks[i])
                        best = (dd, kk, pt)
            target = best[2]
            k = L.root_locus_gain(H, target)
            if not np.isfinite(k) or k < 0:
                k = float(best[1])
        else:
            k = L.root_locus_gain(H, target)
        k = max(0.0, float(np.real(k))) if np.isfinite(k) else 0.0
        self._probe_point = (s, target)
        self.set_gain(k)
        return k

    def _rl_click(self, ev):
        if self.lm is None or ev.inaxes is None or self.rl_plot.busy() or ev.button != 1:
            return
        if ev.xdata is None or ev.ydata is None:
            return
        self.probe(complex(ev.xdata, ev.ydata))

    # ------------------------------------------------------------------ drawing
    def _draw_current(self):
        """Plots are drawn lazily: only the visible tab, whenever it is shown."""
        if self.lm is None:
            return
        if self.tabs.currentWidget() is self.sym_view:
            self.fill_symbolic()
            return
        {2: self.draw_bode, 3: self.draw_rlocus, 4: self.draw_step, 5: self.draw_nyquist}.get(
            self.tabs.currentIndex(), lambda: None)()

    def _name(self):
        o, i = self.current_pair()
        return f"{self.lm.outputs[o]} / {self.lm.inputs[i]}"

    def draw_bode(self):
        if self.lm is None:
            return
        num, den = tf_parts(self.tf())
        curves = [(num, den, "H", lp.C_MAIN)]
        if self.bode_k.isChecked():
            curves = [(self.k * num, den, f"k·H (k = {self.k:.4g})", lp.C_CL), (num, den, "H", lp.C_MAIN)]
        try:
            lp.draw_bode(self.bode_plot.fig, curves, hz=self.bode_hz.isChecked(),
                         show_margins=self.bode_margins.isChecked(), title=f"Bode: {self._name()}")
        except Exception as err:  # noqa: BLE001
            self.bode_plot.message(f"Cannot draw Bode plot: {err}")
            return
        self.bode_plot.draw()

    def draw_rlocus(self):
        if self.lm is None:
            return
        fig = self.rl_plot.fig
        fig.clear()
        ax = fig.add_subplot(111)
        num, den = tf_parts(self.tf())
        br = self._locus[1] if (self._locus is not None and self.rl_show.isChecked()) else None
        title = (f"Root locus of {self._name()}   (closed loop k·H/(1+k·H))" if br is not None
                 else f"Pole-zero map of {self._name()}")
        lp.draw_pzmap(ax, num, den, br, None, None, title=title)
        self._rl_artists = {
            "cl": ax.plot([], [], "s", color=lp.C_CL, ms=8, ls="none", zorder=5,
                          label="closed-loop poles")[0],
            "probe": ax.plot([], [], "+", color="black", ms=12, mew=1.5, ls="none", zorder=6)[0],
            "text": ax.annotate("", xy=(0, 0), xytext=(14, -34), textcoords="offset points",
                                fontsize=9, bbox=dict(boxstyle="round,pad=0.3", fc="#fffbe6",
                                                      ec="#c9b458", alpha=0.95), zorder=7),
        }
        ax.legend(loc="upper left", fontsize=8, framealpha=0.85)
        self._update_rl_markers(draw=False)
        self.rl_plot.draw()

    def _update_rl_markers(self, draw=True):
        if self.lm is None:
            return
        cl = self.closed_loop_poles()
        a = self._rl_artists
        info = [f"<h3>Loop gain k = {self.k:.5g}</h3>",
                "<p style='color:gray'>closed loop k·H/(1+k·H), unity negative feedback</p>"]
        if a:
            a["cl"].set_data(np.real(cl), np.imag(cl))
            a["cl"].set_label(f"closed-loop poles, k = {self.k:.4g}")
            pp = self._probe_point
            if pp is not None:
                s, tgt = pp
                a["probe"].set_data([tgt.real], [tgt.imag])
                a["text"].xy = (tgt.real, tgt.imag)
                a["text"].set_text(f"k = {self.k:.4g}\ns = {fmt_complex(tgt, 4)}")
                a["text"].set_visible(True)
            else:
                a["probe"].set_data([], [])
                a["text"].set_visible(False)
            ax = a["cl"].axes
            if ax.get_legend() is not None:
                ax.legend(loc="upper left", fontsize=8, framealpha=0.85)
        stable = len(cl) == 0 or np.all(np.real(cl) < 0)
        info.append(f"<p><b>Closed loop is {'stable' if stable else 'UNSTABLE'}</b></p>")
        info.append("<p><b>Closed-loop poles</b><br><span style='font-family:monospace'>"
                    + "<br>".join(_esc(fmt_complex(p, 5)) for p in sort_roots(cl)) + "</span></p>")
        dp = dominant(cl)
        if dp is not None:
            info.append(f"<p><b>Dominant pole</b><br>{_esc(fmt_complex(dp, 5))}<br>{_esc(pole_info(dp))}</p>")
            if abs(dp.imag) > 1e-12 and dp.real < 0:
                zeta = -dp.real / abs(dp)
                os_ = 100 * np.exp(-np.pi * zeta / np.sqrt(max(1e-12, 1 - zeta ** 2)))
                info.append(f"<p style='color:gray'>2nd-order estimate: overshoot ≈ {os_:.1f}%, "
                            f"settling (2%) ≈ {4 / -dp.real:.3g} s</p>")
        pp = self._probe_point
        if pp is not None:
            info.append(f"<p style='color:gray'>Probe: clicked {_esc(fmt_complex(pp[0], 4))}, "
                        f"nearest locus point {_esc(fmt_complex(pp[1], 4))}</p>")
        info.append(f"<p style='color:gray'>H(s) = {_esc(L.tf_str(self.tf()))}</p>")
        self.rl_info.setHtml("".join(info))
        if draw and a:
            self.rl_plot.draw()

    def step_data(self, k=None, ramp=False, tend=None):
        """Time responses: dict name -> (t, y); uses the selected TF and gain."""
        num, den = tf_parts(self.tf())
        H = ct.tf(num, den)
        Hc = self.closed_loop_tf(k)
        if tend is None:
            tend = lp.nice_ceil(lp.auto_time([H.poles(), Hc.poles()]))
        t = np.linspace(0, tend, 2001)
        u = t if ramp else np.ones_like(t)
        out = {}
        for name, sys in (("open", H), ("closed", Hc)):
            try:
                out[name] = (t, np.asarray(ct.forced_response(sys, t, u).outputs).ravel())
            except Exception:  # noqa: BLE001
                out[name] = (t, np.full_like(t, np.nan))
        return out

    def draw_step(self):
        if self.lm is None:
            return
        ramp = self.st_ramp.isChecked()
        try:
            tend = float(self.st_tend.text()) if self.st_tend.text().strip() else None
            if tend is not None and tend <= 0:
                raise ValueError
        except ValueError:
            self.st_tend.setText("")
            tend = None
        data = self.step_data(ramp=ramp, tend=tend)
        fig = self.step_plot.fig
        fig.clear()
        ax = fig.add_subplot(111)
        t = data["open"][0]
        ax.plot(t, t if ramp else np.ones_like(t), color=lp.C_REF, lw=1.0, ls="--",
                label="input (ramp)" if ramp else "input (step)")
        rows = []
        num, den = tf_parts(self.tf())
        if self.st_open.isChecked():
            y = data["open"][1]
            ax.plot(t, y, color=lp.C_MAIN, lw=1.7, label="open loop H")
            rows.append(("Open loop H", ct.tf(num, den), t, y))
        if self.st_closed.isChecked():
            y = data["closed"][1]
            ax.plot(t, y, color=lp.C_CL, lw=1.7, label=f"closed loop, k = {self.k:.4g}")
            rows.append((f"Closed loop k = {self.k:.4g}", self.closed_loop_tf(), t, y))
        # keep diverging responses from flattening the plot
        ys = np.concatenate([r[3] for r in rows]) if rows else np.array([0.0])
        ys = ys[np.isfinite(ys)]
        if len(ys) and np.abs(ys).max() > 1e6:
            ax.set_ylim(-10, 10)
        ax.set_xlim(0, t[-1])
        ax.set_xlabel("Time [s]")
        ax.set_ylabel(self.lm.outputs[self.current_pair()[0]])
        ax.set_title(f"{'Ramp' if ramp else 'Step'} response: {self._name()}", loc="left")
        lp.style_axes(ax)
        ax.legend(loc="best")
        self.step_plot.draw()
        self.step_table.setRowCount(len(rows))
        for r, (name, sys, tt, y) in enumerate(rows):
            vals = [name]
            if ramp:
                err = tt[-1] - y[-1] if np.isfinite(y[-1]) else np.nan
                vals += ["—", "—", "—", "—", f"error at t end: {err:.4g}"]
            else:
                info = L.step_info(sys, tt) or {}
                pole_ok = np.all(np.real(sys.poles()) < 0)
                f = lambda key, fmt="{:.4g}": (fmt.format(info[key]) if pole_ok and key in info  # noqa: E731
                                               and np.isfinite(info[key]) else "—")
                vals += [f("RiseTime"), f("Overshoot", "{:.2f}"), f("SettlingTime"), f("Peak"),
                         f("SteadyStateValue") if pole_ok else "unbounded / unstable"]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setTextAlignment(Qt.AlignCenter if c else Qt.AlignLeft | Qt.AlignVCenter)
                self.step_table.setItem(r, c, it)

    def draw_nyquist(self):
        if self.lm is None:
            return
        fig = self.nyq_plot.fig
        fig.clear()
        ax = fig.add_subplot(111)
        num, den = tf_parts(self.tf())
        try:
            lp.draw_nyquist(ax, num, den, title=f"Nyquist: {self._name()}")
        except Exception as err:  # noqa: BLE001
            self.nyq_plot.message(f"Cannot draw Nyquist diagram: {err}")
            return
        self.nyq_plot.draw()

    # ------------------------------------------------------------------ actions
    def copy_text(self):
        txt = self.tf_plain_text()
        QGuiApplication.clipboard().setText(txt)
        self._info("Copied to the clipboard.")
        return txt

    def matlab_code(self) -> str:
        return L.matlab_script(self.lm) if self.lm is not None else ""

    def export_matlab(self, path=None):
        if self.lm is None:
            return None
        if not path:
            start = os.path.join(os.path.dirname(self.session.path or ""), "linear_model.m")
            path, _f = QFileDialog.getSaveFileName(self, "Export MATLAB script", start, "MATLAB script (*.m)")
            if not path:
                return None
        if not path.endswith(".m"):
            path += ".m"
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(self.matlab_code())
        except OSError as err:
            self._error(f"Could not save {path}: {err}")
            return None
        self._info(f"Saved {path}")
        return path

    def open_in_matlab(self):
        if self.lm is None:
            return
        path = os.path.join(tempfile.mkdtemp(prefix="bondsim_"), "linear_model.m")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.matlab_code())
        if mlab.open_in_matlab(path):
            self._info(f"Opening {path} in MATLAB (this can take a while)…")
        else:
            self._error("MATLAB could not be started.")

    def run_in_matlab(self):
        if self.lm is None or self._matlab_worker is not None:
            return
        code = self.matlab_code() + "disp('poles of G:'); disp(pole(G));\n"
        self.tabs.setCurrentWidget(self.matlab_out)
        self.matlab_out.setPlainText("Starting MATLAB (10–30 s)…\n")
        self.b_run.setEnabled(False)

        def job(progress, cancelled):
            return mlab.run_script(code)

        def done(res):
            rc, text = res
            self._matlab_worker = None
            self.b_run.setEnabled(True)
            self.matlab_out.setPlainText(text + f"\n[MATLAB exit code {rc}]")

        def fail(msg):
            self._matlab_worker = None
            self.b_run.setEnabled(True)
            self.matlab_out.setPlainText(f"MATLAB failed:\n{msg}")

        self._matlab_worker = run_in_thread(self, job, on_done=done, on_error=fail)

    def insert_block(self):
        """Insert the linear model into the main diagram: TransferFunction for
        SISO models, StateSpace otherwise. Returns the new component."""
        lm = self.lm
        if lm is None:
            return None
        project = self.session.project
        pos = _place_pos(project)
        self.session.begin_edit()
        if len(lm.inputs) == 1 and len(lm.outputs) == 1:
            num, den = tf_parts(self.tf(0, 0))
            comp = mdl.new_component(project.main, "TransferFunction", pos, name="H_lin")
            comp.params["numerator"] = fmt_vec(num, 12)
            comp.params["denominator"] = fmt_vec(den, 12)
            desc = f"TransferFunction '{comp.name}' = {L.tf_str(self.tf(0, 0))}"
        else:
            comp = mdl.new_component(project.main, "StateSpace", pos, name="SS_lin")
            for key, M in zip("ABCD", (lm.A, lm.B, lm.C, lm.D)):
                comp.params[key] = L.matrix_text(M, 12)
            desc = (f"StateSpace '{comp.name}' ({len(lm.states)} states, inputs "
                    f"{', '.join(lm.inputs)} → outputs {', '.join(lm.outputs)})")
        self.session.mark_changed()
        self.session.message.emit("info", f"Inserted {desc}")
        self._info(f"Inserted {desc}. Connect its ports in the diagram.")
        return comp

    def open_discretize(self):
        if self.lm is None:
            return None
        num, den = tf_parts(self.tf())
        dlg = DiscretizeDialog(self, fmt_vec(num), fmt_vec(den))
        if dlg.exec():
            res = dlg.result()
            ans = QMessageBox.question(
                self, "Insert discrete block",
                f"H(z) = ({res['num']}) / ({res['den']}),  Ts = {res['ts']:g} s ({res['method']}).\n\n"
                "Insert it as a DiscreteTransferFunction block in the main diagram?")
            if ans == QMessageBox.Yes:
                self.session.begin_edit()
                comp = mdl.new_component(self.session.project.main, "DiscreteTransferFunction",
                                         _place_pos(self.session.project), name="Hz")
                comp.params.update({"numerator": res["num"], "denominator": res["den"],
                                    "sample_time": fmt_num(res["ts"])})
                self.session.mark_changed()
                self.session.message.emit("info", f"Inserted DiscreteTransferFunction '{comp.name}'")
            return res
        return None

    def open_control_design(self):
        if self.lm is None:
            return None
        dlg = ControlDesignDialog(self.session, self.parent() or self, linear_model=self.lm)
        self._children.append(dlg)
        dlg.show()
        return dlg


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ============================================================================ discretize


class DiscretizeDialog(QDialog):
    """s -> z converter (modal). ``exec()`` then ``result()`` ->
    dict(num, den, ts, method)."""

    METHODS = [("Forward Euler", "euler"), ("Backward Euler", "backward"), ("Tustin (bilinear)", "tustin"),
               ("Zero-order hold (ZOH)", "zoh"), ("Matched pole-zero", "matched")]

    def __init__(self, parent=None, num="[1]", den="[1 1]"):
        super().__init__(parent)
        self.setWindowTitle("Discretize (s → z)")
        self.resize(820, 600)
        self._res = None
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.num = QLineEdit(num)
        self.den = QLineEdit(den)
        for e in (self.num, self.den):
            e.setFont(mono_font())
            e.textChanged.connect(self._schedule)
        form.addRow("Numerator (s):", self.num)
        form.addRow("Denominator (s):", self.den)
        srow = QHBoxLayout()
        self.freq = QDoubleSpinBox()
        self.freq.setDecimals(4)
        self.freq.setRange(1e-4, 1e9)      # after setDecimals: a smaller minimum would round to 0 Hz
        self.freq.setValue(2000.0)
        self.freq.setSuffix(" Hz")
        self.ts = QLineEdit("0.0005")
        self.ts.setFixedWidth(110)
        self.freq.valueChanged.connect(self._freq_changed)
        self.ts.editingFinished.connect(self._ts_changed)
        srow.addWidget(QLabel("Sample frequency"))
        srow.addWidget(self.freq)
        srow.addSpacing(12)
        srow.addWidget(QLabel("Sample time Ts [s]"))
        srow.addWidget(self.ts)
        srow.addStretch(1)
        form.addRow("Sampling:", srow)
        self.method = QComboBox()
        for label, key in self.METHODS:
            self.method.addItem(label, key)
        self.method.currentIndexChanged.connect(self._schedule)
        form.addRow("Method:", self.method)
        lay.addLayout(form)
        self.out = QTextBrowser()
        self.out.setMaximumHeight(130)
        lay.addWidget(self.out)
        self.plot = PlotPanel(figsize=(6, 3))
        lay.addWidget(self.plot, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        self.ok_btn = bb.button(QDialogButtonBox.Ok)
        lay.addWidget(bb)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self.update_result)
        self.update_result()

    def _schedule(self, *_):
        self._timer.start()

    def _freq_changed(self, f):
        if f <= 0:
            return
        with QSignalBlocker(self.ts):
            self.ts.setText(fmt_num(1.0 / f, 8))
        self._schedule()

    def _ts_changed(self):
        try:
            ts = float(_eval_elem(self.ts.text()))
            if ts <= 0:
                raise ValueError
        except ValueError:
            self.ts.setText(fmt_num(1.0 / self.freq.value(), 8))
            return
        with QSignalBlocker(self.freq):
            self.freq.setValue(1.0 / ts)
        self._schedule()

    def set_sample_time(self, ts: float):
        self.ts.setText(fmt_num(ts, 10))
        self._ts_changed()
        self.update_result()

    def set_method(self, key: str):
        for i in range(self.method.count()):
            if self.method.itemData(i) == key:
                self.method.setCurrentIndex(i)
        self.update_result()

    def sample_time(self) -> float:
        try:
            return float(_eval_elem(self.ts.text()))
        except ValueError:
            f = self.freq.value()
            return 1.0 / f if f > 0 else 0.0

    def update_result(self):
        self._timer.stop()
        try:
            num = parse_vector(self.num.text())
            den = parse_vector(self.den.text())
            num, den = clean_poly(num), clean_poly(den)
            if len(np.trim_zeros(den, "f")) == 0:
                raise ValueError("denominator is zero")
            if len(num) > len(den):
                raise ValueError("improper transfer function (numerator degree > denominator degree)")
            ts = self.sample_time()
            if ts <= 0:
                raise ValueError("sample time must be positive")
            method = self.method.currentData()
            Hs = ct.tf(num, den)
            Hz = clean_tf(L.discretize(Hs, ts, method))
        except Exception as err:  # noqa: BLE001
            self._res = None
            self.ok_btn.setEnabled(False)
            self.out.setHtml(f"<p style='color:#b00020'>{_esc(err)}</p>")
            self.plot.message("")
            return
        nz, dz = tf_parts(Hz)
        self._res = dict(num=fmt_vec(nz), den=fmt_vec(dz), ts=float(ts), method=method)
        self.ok_btn.setEnabled(True)
        pz = np.abs(np.roots(dz)) if len(dz) > 1 else np.array([])
        stab = "stable" if np.all(pz < 1) else "UNSTABLE (pole outside the unit circle)"
        self.out.setHtml(
            "<style>.v{font-family:monospace;font-size:11pt}</style>"
            f"<p>H(z) = <span class='v'>{_esc(L.tf_str(Hz, 'z'))}</span></p>"
            f"<p>num = <span class='v'>{self._res['num']}</span>&nbsp;&nbsp;&nbsp; den = "
            f"<span class='v'>{self._res['den']}</span>&nbsp;&nbsp; (Ts = {ts:g} s, {stab})</p>"
            f"<p style='color:gray'>H(s) = {_esc(L.tf_str(Hs))}; discrete poles: "
            f"{_esc(fmt_clist(np.roots(dz) if len(dz) > 1 else [], 6))}</p>")
        self._plot(Hs, Hz, ts)

    def _plot(self, Hs, Hz, ts):
        fig = self.plot.fig
        fig.clear()
        ax = fig.add_subplot(111)
        try:
            tend = lp.nice_ceil(lp.auto_time([Hs.poles()]))
            tend = max(tend, 20 * ts)
            nsteps = int(min(4000, np.ceil(tend / ts)))
            tend = nsteps * ts
            t = np.linspace(0, tend, 1500)
            yc = np.asarray(ct.step_response(Hs, t).outputs).ravel()
            td = np.arange(nsteps + 1) * ts
            yd = np.asarray(ct.step_response(Hz, td).outputs).ravel()
            ax.plot(t, yc, color=lp.C_MAIN, lw=1.7, label="continuous H(s)")
            ax.step(td, yd, where="post", color=lp.C_CL, lw=1.3, label=f"discrete H(z), Ts = {ts:g} s")
            if np.abs(yd).max() > 1e6:
                ax.set_ylim(-10, 10)
            ax.set_xlim(0, tend)
        except Exception as err:  # noqa: BLE001
            ax.text(0.5, 0.5, f"cannot simulate: {err}", ha="center", transform=ax.transAxes)
        ax.set_xlabel("Time [s]")
        ax.set_title("Step response: continuous vs discrete", loc="left")
        lp.style_axes(ax)
        ax.legend(loc="best")
        self.plot.draw()

    def accept(self):
        self.update_result()
        if self._res is None:
            return
        super().accept()

    def result(self):  # noqa: D401 - API: the conversion result (overrides QDialog.result)
        return dict(self._res) if self._res else None


# ============================================================================ control design


class MatrixEdit(QPlainTextEdit):
    def __init__(self, text="", height=70, parent=None):
        super().__init__(text, parent)
        self.setFont(mono_font())
        self.setTabChangesFocus(True)
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.setMinimumHeight(40)
        self.setMaximumHeight(height)

    def focusInEvent(self, ev):
        super().focusInEvent(ev)
        w = self.window()
        if hasattr(w, "_last_editor"):
            w._last_editor = self


class ControlDesignDialog(QDialog):
    """State-feedback / observer design (non-modal)."""

    def __init__(self, session=None, parent=None, linear_model: L.LinearModel | None = None):
        super().__init__(parent)
        self.session = session
        self.setWindowTitle("Control Design")
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        self.setModal(False)
        self.resize(1200, 820)
        self.A = self.B = self.C = self.D = None
        self.states: list[str] = []
        self.K = None               # continuous state feedback u = -K x (last design)
        self.K_source = ""
        self.designs = {}           # 'pole placement' | 'LQR' -> K
        self.P = None
        self.L = None               # observer gain
        self.Kd = None
        self.sysd = None
        self.preview_kind = None    # 'cont' | 'disc'
        self._last_editor = None
        self._lin_dialog = None
        self._build()
        if linear_model is not None:
            self.load_linear_model(linear_model)
        else:
            self.set_matrices([[0, 1], [0, 0]], [[0], [1]], [[1, 0]], [[0]], ["x1", "x2"])

    # ------------------------------------------------------------------ layout
    def _build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split)

        # plant
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 4, 0)
        ll.addWidget(QLabel("<b>Plant</b>  ẋ = A x + B u,  y = C x + D u   (MATLAB syntax)"))
        g = QGridLayout()
        self.eA, self.eB, self.eC, self.eD = (MatrixEdit(height=130), MatrixEdit(height=110),
                                              MatrixEdit(height=80), MatrixEdit(height=60))
        for r, (lab, e) in enumerate((("A", self.eA), ("B", self.eB), ("C", self.eC), ("D", self.eD))):
            g.addWidget(QLabel(f"<b>{lab}</b>"), r, 0, Qt.AlignTop)
            g.addWidget(e, r, 1)
        self.eStates = QLineEdit()
        self.eStates.setPlaceholderText("x1, x2, …")
        g.addWidget(QLabel("states"), 4, 0)
        g.addWidget(self.eStates, 4, 1)
        ll.addLayout(g)
        row = QHBoxLayout()
        row.addWidget(_btn("Apply", self.apply_plant, "Read the matrices and check the plant"))
        row.addWidget(_btn("Paste from MATLAB", self.paste_matlab,
                           "Paste 'A = [..]; B = [..]; …' or one matrix into the last focused box"))
        row.addWidget(_btn("Linearize model…", self.linearize_new,
                           "Open the linearization window; its next result is loaded here"))
        ll.addLayout(row)
        self.plant_info = QLabel("")
        self.plant_info.setWordWrap(True)
        self.plant_info.setTextFormat(Qt.RichText)
        self.plant_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ll.addWidget(self.plant_info)
        ll.addWidget(_hline())
        sign = QLabel("<b>Sign convention:</b> all gains are for <b>u = −K·x</b> (as MATLAB's "
                      "<i>place</i>/<i>lqr</i>). The inserted MatrixGain block contains <b>−K</b> so "
                      "that its output is directly u. The observer block has inputs [u; y] and "
                      "outputs x̂.")
        sign.setWordWrap(True)
        sign.setStyleSheet("color: #444;")
        ll.addWidget(sign)
        self.neg_k = QCheckBox("Insert MatrixGain as −K (output = u)")
        self.neg_k.setChecked(True)
        ll.addWidget(self.neg_k)
        ib = QGridLayout()
        self.b_ins_k = _btn("Insert K (MatrixGain)", lambda: self.insert_gain())
        self.b_ins_kd = _btn("Insert discrete K", lambda: self.insert_gain(discrete=True))
        self.b_ins_obs = _btn("Insert observer (StateSpace)", lambda: self.insert_observer())
        self.b_export = _btn("Export .m…", lambda: self.export_matlab())
        ib.addWidget(self.b_ins_k, 0, 0)
        ib.addWidget(self.b_ins_kd, 0, 1)
        ib.addWidget(self.b_ins_obs, 1, 0)
        ib.addWidget(self.b_export, 1, 1)
        ll.addLayout(ib)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ll.addWidget(self.status)
        ll.addStretch(1)
        left.setMinimumWidth(330)
        split.addWidget(left)

        # design + preview
        rsplit = QSplitter(Qt.Vertical)
        self.tabs = QTabWidget()
        self._build_place_tab()
        self._build_lqr_tab()
        self._build_obs_tab()
        self._build_disc_tab()
        self.tabs.currentChanged.connect(self._tab_changed)
        rsplit.addWidget(self.tabs)
        prev = QWidget()
        pl = QVBoxLayout(prev)
        pl.setContentsMargins(0, 4, 0, 0)
        pr = QHBoxLayout()
        pr.addWidget(QLabel("<b>Preview</b> — initial condition x0:"))
        self.x0 = QLineEdit()
        self.x0.setFont(mono_font())
        self.x0.setMinimumWidth(160)
        self.x0.editingFinished.connect(self.update_preview)
        pr.addWidget(self.x0, 1)
        pr.addWidget(QLabel("t end:"))
        self.p_tend = QLineEdit()
        self.p_tend.setPlaceholderText("auto")
        self.p_tend.setFixedWidth(70)
        self.p_tend.editingFinished.connect(self.update_preview)
        pr.addWidget(self.p_tend)
        self.p_obs = QCheckBox("with observer (x̂(0) = 0)")
        self.p_obs.toggled.connect(lambda *_: self.update_preview())
        pr.addWidget(self.p_obs)
        pl.addLayout(pr)
        self.preview = PlotPanel(figsize=(6, 3.6))
        pl.addWidget(self.preview, 1)
        rsplit.addWidget(prev)
        rsplit.setSizes([340, 460])
        split.addWidget(rsplit)
        split.setSizes([360, 840])

    def _result_box(self):
        t = QTextBrowser()
        t.setMinimumHeight(110)
        return t

    def _build_place_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(QLabel("Desired closed-loop poles:"))
        self.pp_poles = QLineEdit()
        self.pp_poles.setFont(mono_font())
        self.pp_poles.setPlaceholderText("e.g.  -2+1j, -2-1j, -5, -6")
        self.pp_poles.returnPressed.connect(self.do_place)
        row.addWidget(self.pp_poles, 1)
        row.addWidget(_btn("Compute K", self.do_place))
        v.addLayout(row)
        self.pp_out = self._result_box()
        v.addWidget(self.pp_out, 1)
        self.tabs.addTab(w, "Pole placement")

    def _build_lqr_tab(self):
        w = QWidget()
        h = QHBoxLayout(w)
        left = QVBoxLayout()
        g = QGridLayout()
        self.eQ = MatrixEdit(height=110)
        self.eR = MatrixEdit(height=50)
        g.addWidget(QLabel("<b>Q</b> (state weight)"), 0, 0)
        g.addWidget(self.eQ, 1, 0)
        g.addWidget(QLabel("<b>R</b> (input weight)"), 2, 0)
        g.addWidget(self.eR, 3, 0)
        left.addLayout(g)
        left.addWidget(_btn("Compute LQR", self.do_lqr))
        self.lqr_out = self._result_box()
        left.addWidget(self.lqr_out, 1)
        h.addLayout(left, 3)
        bry = QGroupBox("Bryson's rule")
        bl = QVBoxLayout(bry)
        lab = QLabel("Q = diag(1/x_max²), R = diag(1/u_max²). Empty or 0 = do not weight that state.")
        lab.setWordWrap(True)
        lab.setStyleSheet("color: gray;")
        bl.addWidget(lab)
        self.bry_table = QTableWidget(0, 1)
        self.bry_table.setHorizontalHeaderLabels(["max allowed deviation"])
        self.bry_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        bl.addWidget(self.bry_table, 1)
        bl.addWidget(_btn("Fill Q and R", self.apply_bryson))
        h.addWidget(bry, 2)
        self.tabs.addTab(w, "LQR")

    def _build_obs_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        g = QGridLayout()
        self.ob_manual = QRadioButton("Observer poles:")
        self.ob_faster = QRadioButton("Controller poles ×")
        self.ob_faster.setChecked(True)
        grp = QButtonGroup(w)
        grp.addButton(self.ob_manual)
        grp.addButton(self.ob_faster)
        self.ob_poles = QLineEdit()
        self.ob_poles.setFont(mono_font())
        self.ob_poles.setPlaceholderText("e.g.  -20, -21, -22, -23")
        self.ob_poles.textEdited.connect(lambda *_: self.ob_manual.setChecked(True))
        self.ob_n = QDoubleSpinBox()
        self.ob_n.setRange(1.0, 1000.0)
        self.ob_n.setValue(5.0)
        self.ob_n.setSuffix("  (N× faster than eig(A−BK))")
        g.addWidget(self.ob_faster, 0, 0)
        g.addWidget(self.ob_n, 0, 1)
        g.addWidget(self.ob_manual, 1, 0)
        g.addWidget(self.ob_poles, 1, 1)
        g.addWidget(_btn("Compute L", self.do_observer), 0, 2, 2, 1)
        g.setColumnStretch(1, 1)
        v.addLayout(g)
        self.ob_out = self._result_box()
        v.addWidget(self.ob_out, 1)
        self.tabs.addTab(w, "Observer")

    def _build_disc_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(QLabel("Sample time Ts:"))
        self.d_ts = QLineEdit("0.0005")
        self.d_ts.setFixedWidth(100)
        self.d_ts.editingFinished.connect(self._ts_label)
        row.addWidget(self.d_ts)
        self.d_hz = QLabel("")
        self.d_hz.setStyleSheet("color: gray;")
        row.addWidget(self.d_hz)
        row.addSpacing(12)
        row.addWidget(QLabel("Design:"))
        self.d_method = QComboBox()
        self.d_method.addItem("Discrete LQR (dlqr, Q and R from the LQR tab)", "dlqr")
        self.d_method.addItem("Discrete pole placement (s-plane poles → z = e^{sTs})", "place_s")
        self.d_method.addItem("Discrete pole placement (z-plane poles)", "place_z")
        row.addWidget(self.d_method, 1)
        v.addLayout(row)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Poles:"))
        self.d_poles = QLineEdit()
        self.d_poles.setFont(mono_font())
        self.d_poles.setPlaceholderText("for pole placement (empty = use the pole-placement tab)")
        row2.addWidget(self.d_poles, 1)
        row2.addWidget(_btn("c2d (ZOH) + design", self.do_discrete))
        v.addLayout(row2)
        self.d_out = self._result_box()
        v.addWidget(self.d_out, 1)
        self.tabs.addTab(w, "Discrete")
        self._ts_label()

    def _tab_changed(self, idx):
        """Preview the design of the visible tab (if it has been computed)."""
        src = {0: "pole placement", 1: "LQR"}.get(idx)
        if src in self.designs:
            self.K, self.K_source, self.preview_kind = self.designs[src], src, "cont"
            self.update_preview()
        elif idx == 3 and self.Kd is not None and self.preview_kind != "disc":
            self.preview_kind = "disc"
            self.update_preview()
        elif idx in (0, 1, 2) and self.preview_kind == "disc" and self.K is not None:
            self.preview_kind = "cont"
            self.update_preview()

    def _ts_label(self):
        try:
            ts = float(_eval_elem(self.d_ts.text()))
            self.d_hz.setText(f"= {1 / ts:g} Hz")
        except (ValueError, ZeroDivisionError):
            self.d_hz.setText("invalid")

    # ------------------------------------------------------------------ plant
    def set_matrices(self, A, B, C, D=None, states=None):
        A = np.atleast_2d(np.asarray(A, float))
        B = np.atleast_2d(np.asarray(B, float))
        C = np.atleast_2d(np.asarray(C, float))
        D = np.zeros((C.shape[0], B.shape[1])) if D is None else np.atleast_2d(np.asarray(D, float))
        self.eA.setPlainText(matrix_block(A))
        self.eB.setPlainText(matrix_block(B))
        self.eC.setPlainText(matrix_block(C))
        self.eD.setPlainText(matrix_block(D))
        self.eStates.setText(", ".join(states or [f"x{i + 1}" for i in range(A.shape[0])]))
        return self.apply_plant()

    def load_linear_model(self, lm: L.LinearModel):
        ok = self.set_matrices(lm.A, lm.B, lm.C, lm.D, list(lm.states))
        self.setWindowTitle(f"Control Design — {', '.join(lm.inputs)} → {', '.join(lm.outputs)}")
        return ok

    def apply_plant(self) -> bool:
        try:
            A = parse_matrix(self.eA.toPlainText())
            B = parse_matrix(self.eB.toPlainText())
            C = parse_matrix(self.eC.toPlainText())
            dt = self.eD.toPlainText().strip()
            D = parse_matrix(dt) if dt else np.zeros((0, 0))
            n = A.shape[0]
            if A.shape != (n, n) or n == 0:
                raise ValueError("A must be a non-empty square matrix")
            if B.shape[0] != n:
                raise ValueError(f"B must have {n} rows (it has {B.shape[0]})")
            if C.shape[1] != n:
                raise ValueError(f"C must have {n} columns (it has {C.shape[1]})")
            if D.size == 0 or (D.shape == (1, 1) and D[0, 0] == 0):
                D = np.zeros((C.shape[0], B.shape[1]))
            if D.shape != (C.shape[0], B.shape[1]):
                raise ValueError(f"D must be {C.shape[0]}×{B.shape[1]}")
        except ValueError as err:
            self._plant_error(str(err))
            return False
        names = [s.strip() for s in self.eStates.text().split(",") if s.strip()]
        if len(names) != n:
            names = [f"x{i + 1}" for i in range(n)]
            self.eStates.setText(", ".join(names))
        changed = (self.A is None or self.A.shape != A.shape or self.B.shape != B.shape
                   or self.C.shape != C.shape)
        self.A, self.B, self.C, self.D, self.states = A, B, C, D, names
        self.K = self.P = self.L = self.Kd = self.sysd = None
        self.designs = {}
        self.preview_kind = None
        rc, ro = L.ctrb_rank(A, B), L.obsv_rank(A, C)
        tc, okc = rank_verdict("Controllability", rc, n)
        to, oko = rank_verdict("Observability", ro, n)
        eig = np.linalg.eigvals(A)
        col = lambda ok: "#2e7d32" if ok else "#b00020"  # noqa: E731
        self.plant_info.setText(
            f"{n} states, {B.shape[1]} input(s), {C.shape[0]} output(s).<br>"
            f"Open-loop poles: <span style='font-family:monospace'>{_esc(fmt_clist(eig))}</span><br>"
            f"<span style='color:{col(okc)}'>{_esc(tc)}</span><br>"
            f"<span style='color:{col(oko)}'>{_esc(to)}</span>")
        self.ctrb_rank, self.obsv_rank = rc, ro
        if changed or not self.eQ.toPlainText().strip():
            self.eQ.setPlainText(matrix_block(np.eye(n)))
            self.eR.setPlainText(matrix_block(np.eye(B.shape[1])))
            x0 = np.zeros(n)
            x0[0] = 0.1
            self.x0.setText(fmt_vec(x0))
        self._fill_bryson_rows()
        for box in (self.pp_out, self.lqr_out, self.ob_out, self.d_out):
            box.setHtml("")
        self.update_preview()
        self._status("")
        return True

    def _plant_error(self, msg):
        self.plant_info.setText(f"<span style='color:#b00020'>{_esc(msg)}</span>")

    def _fill_bryson_rows(self):
        n, m = len(self.states), self.B.shape[1]
        old = {}
        for r in range(self.bry_table.rowCount()):
            h = self.bry_table.verticalHeaderItem(r)
            it = self.bry_table.item(r, 0)
            if h and it:
                old[h.text()] = it.text()
        labels = list(self.states) + [f"u{j + 1} (input)" for j in range(m)]
        self.bry_table.setRowCount(n + m)
        self.bry_table.setVerticalHeaderLabels(labels)
        for r, lab in enumerate(labels):
            self.bry_table.setItem(r, 0, QTableWidgetItem(old.get(lab, "1")))

    def paste_matlab(self, text=None):
        """Read 'A = [..]; B = [..]' assignments (or one matrix into the last focused box)."""
        text = QGuiApplication.clipboard().text() if text is None else text
        found = {}
        for m in re.finditer(r"\b([ABCDQR])\s*=\s*(\[[^\]]*\]|[-+0-9.eE]+)", text):
            found[m.group(1)] = m.group(2)
        editors = {"A": self.eA, "B": self.eB, "C": self.eC, "D": self.eD, "Q": self.eQ, "R": self.eR}
        if found:
            for k, v in found.items():
                try:
                    parse_matrix(v)     # validate
                except ValueError as err:
                    self._status(f"Cannot read {k} from the clipboard: {err}", error=True)
                    return False
            for k, v in found.items():
                editors[k].setPlainText(v)
        else:
            try:
                M = parse_matrix(text)
            except ValueError as err:
                self._status(f"Clipboard is not a MATLAB matrix: {err}", error=True)
                return False
            target = self._last_editor or self.eA
            target.setPlainText(matrix_block(M))
        if set(found) & set("ABCD") or not found:
            return self.apply_plant()
        return True

    def linearize_new(self):
        if self.session is None:
            self._status("No model session available.", error=True)
            return
        if self._lin_dialog is None:
            self._lin_dialog = LinearizationDialog(self.session, self)
            self._lin_dialog.linearized.connect(self._from_linearization)
        self._lin_dialog.show()
        self._lin_dialog.raise_()

    def _from_linearization(self, lm):
        self.load_linear_model(lm)
        self._status("Loaded the new linearization.")
        self.raise_()

    def _status(self, text, error=False):
        self.status.setStyleSheet("color: #b00020;" if error else "color: #2e7d32;")
        self.status.setText(text)

    # ------------------------------------------------------------------ design
    def _need_plant(self):
        if self.A is None:
            raise ValueError("enter a valid plant first")

    def _gain_html(self, K, name="K"):
        rows = "".join("<tr>" + "".join(f"<td align='right'>{fmt_num(v, 6)}</td>" for v in row) + "</tr>"
                       for row in np.atleast_2d(K))
        hdr = "<tr>" + "".join(f"<th>{_esc(s)}</th>" for s in self.states) + "</tr>" if name.startswith("K") else ""
        return (f"<p><b>{name}</b> = <span style='font-family:monospace'>{L.matlab_matrix(K)}</span></p>"
                f"<table border='1' cellspacing='0' cellpadding='3' style='border-color:#ccc'>"
                f"{hdr}{rows}</table>")

    def _eig_html(self, title, E, discrete=False, ts=None):
        if discrete:
            items = [f"{fmt_complex(z)}  (|z| = {abs(z):.4f}, s ≈ {fmt_complex(np.log(complex(z)) / ts, 4)})"
                     for z in sort_roots(E)]
        else:
            items = [f"{fmt_complex(p)}   — {pole_info(p)}" for p in sort_roots(E)]
        return (f"<p><b>{title}</b><br><span style='font-family:monospace'>"
                + "<br>".join(_esc(s) for s in items) + "</span></p>")

    def _err(self, box, err):
        box.setHtml(f"<p style='color:#b00020'>{_esc(err)}</p>")

    def do_place(self, poles=None):
        """Pole placement; returns K (or None on error)."""
        try:
            self._need_plant()
            if poles is not None:
                self.pp_poles.setText(", ".join(fmt_complex(p, 10) for p in np.atleast_1d(poles)))
            p = parse_poles(self.pp_poles.text())
            n = self.A.shape[0]
            if len(p) != n:
                raise ValueError(f"give exactly {n} poles (one per state), got {len(p)}")
            if self.ctrb_rank < n:
                raise ValueError("the plant is not controllable; pole placement is impossible")
            try:
                K = L.place(self.A, self.B, p)
            except Exception as err:  # noqa: BLE001
                if self.B.shape[1] == 1:
                    K = np.atleast_2d(ct.acker(self.A, self.B, p))   # repeated poles
                else:
                    raise ValueError(str(err)) from None
        except ValueError as err:
            self._err(self.pp_out, err)
            return None
        self.K, self.K_source = np.real(K), "pole placement"
        self.designs["pole placement"] = self.K
        E = np.linalg.eigvals(self.A - self.B @ self.K)
        self.pp_out.setHtml(self._gain_html(self.K) + self._eig_html("Closed-loop eigenvalues eig(A − B K)", E))
        self.preview_kind = "cont"
        self.update_preview()
        return self.K

    def apply_bryson(self):
        n, m = len(self.states), self.B.shape[1]
        vals = []
        for r in range(n + m):
            it = self.bry_table.item(r, 0)
            t = it.text().strip() if it else ""
            try:
                vals.append(float(_eval_elem(t)) if t else 0.0)
            except ValueError:
                self._err(self.lqr_out, f"row {r + 1}: cannot read '{t}'")
                return None
        if any(v <= 0 for v in vals[n:]):
            self._err(self.lqr_out, "every input needs a positive maximum")
            return None
        Q, R = L.bryson(vals[:n], vals[n:])
        self.eQ.setPlainText(matrix_block(Q, 6))
        self.eR.setPlainText(matrix_block(R, 6))
        return Q, R

    def set_bryson(self, x_max, u_max):
        for r, v in enumerate(list(x_max) + list(u_max)):
            self.bry_table.setItem(r, 0, QTableWidgetItem("" if v is None else fmt_num(v)))
        return self.apply_bryson()

    def _QR(self):
        n, m = self.A.shape[0], self.B.shape[1]
        Q = parse_matrix(self.eQ.toPlainText())
        R = parse_matrix(self.eR.toPlainText())
        if Q.shape == (1, n) or Q.shape == (n, 1):
            Q = np.diag(Q.ravel())
        if R.shape == (1, m) and m > 1:
            R = np.diag(R.ravel())
        if Q.shape != (n, n):
            raise ValueError(f"Q must be {n}×{n} (or a vector of {n} diagonal entries)")
        if R.shape != (m, m):
            raise ValueError(f"R must be {m}×{m}")
        if np.any(np.linalg.eigvalsh((R + R.T) / 2) <= 0):
            raise ValueError("R must be positive definite")
        return Q, R

    def do_lqr(self):
        try:
            self._need_plant()
            Q, R = self._QR()
            K, P, E = L.lqr(self.A, self.B, Q, R)
        except Exception as err:  # noqa: BLE001
            msg = str(err)
            if "stabiliz" in msg.lower() or "singular" in msg.lower() or "eigenvalues" in msg.lower():
                msg += " — check that (A, B) is stabilizable and every unstable mode is weighted in Q."
            self._err(self.lqr_out, msg)
            return None
        self.K, self.P, self.K_source = K, P, "LQR"
        self.designs["LQR"] = K
        self.lqr_out.setHtml(self._gain_html(K) + self._eig_html("Closed-loop eigenvalues eig(A − B K)", E)
                             + f"<p><b>P</b> (Riccati) = <span style='font-family:monospace'>"
                             f"{L.matrix_text(P, 5)}</span></p>")
        self.preview_kind = "cont"
        self.update_preview()
        return K, P, E

    def do_observer(self, poles=None):
        try:
            self._need_plant()
            n = self.A.shape[0]
            if poles is not None:
                self.ob_manual.setChecked(True)
                self.ob_poles.setText(", ".join(fmt_complex(p, 10) for p in np.atleast_1d(poles)))
            if self.ob_faster.isChecked():
                if self.K is None:
                    raise ValueError("design a controller first (or enter observer poles)")
                p = self.ob_n.value() * np.linalg.eigvals(self.A - self.B @ self.K)
                # make them distinct for place()
                p = np.array([z if abs(z.imag) > 1e-9 else complex(z.real * (1 + 1e-3 * i), 0)
                              for i, z in enumerate(sort_roots(p))])
                p = p.real if np.all(np.abs(p.imag) < 1e-12) else p
            else:
                p = parse_poles(self.ob_poles.text())
            if len(p) != n:
                raise ValueError(f"give exactly {n} observer poles, got {len(p)}")
            if self.obsv_rank < n:
                raise ValueError("the plant is not observable; the observer poles cannot be placed")
            try:
                Lg = L.observer_gain(self.A, self.C, p)
            except Exception as err:  # noqa: BLE001
                if self.C.shape[0] == 1:
                    Lg = np.atleast_2d(ct.acker(self.A.T, self.C.T, p)).T
                else:
                    raise ValueError(str(err)) from None
        except ValueError as err:
            self._err(self.ob_out, err)
            return None
        self.L = np.real(Lg)
        E = np.linalg.eigvals(self.A - self.L @ self.C)
        Ao, Bo, Co, Do = L.observer_ss(self.A, self.B, self.C, self.L, self.D)
        self.ob_out.setHtml(
            self._gain_html(self.L, "L")
            + self._eig_html("Observer eigenvalues eig(A − L C)", E)
            + "<p><b>Observer block</b> (inputs [u; y], outputs x̂):<br>"
              "<span style='font-family:monospace'>"
            + "<br>".join(f"{k} = {L.matrix_text(M, 6)}" for k, M in zip(("Ao", "Bo", "Co", "Do"),
                                                                           (Ao, Bo, Co, Do)))
            + "</span></p>")
        if self.K is not None:
            self.p_obs.setChecked(True)
        self.update_preview()
        return self.L

    def do_discrete(self):
        try:
            self._need_plant()
            ts = float(_eval_elem(self.d_ts.text()))
            if ts <= 0:
                raise ValueError("Ts must be positive")
            sysd = ct.sample_system(ct.ss(self.A, self.B, self.C, self.D), ts, method="zoh")
            Ad, Bd = np.asarray(sysd.A), np.asarray(sysd.B)
            n = Ad.shape[0]
            kind = self.d_method.currentData()
            extra = ""
            if kind == "dlqr":
                Q, R = self._QR()
                Kd, Pd, E = L.dlqr(Ad, Bd, Q, R)
                extra = f"<p>dlqr with Q, R from the LQR tab.</p>"
            else:
                txt = self.d_poles.text().strip() or self.pp_poles.text()
                p = parse_poles(txt)
                if len(p) != n:
                    raise ValueError(f"give exactly {n} poles")
                z = np.exp(np.asarray(p, complex) * ts) if kind == "place_s" else np.asarray(p, complex)
                z = z.real if np.all(np.abs(z.imag) < 1e-12) else z
                try:
                    Kd = L.place(Ad, Bd, z)
                except Exception as err:  # noqa: BLE001
                    if Bd.shape[1] == 1:
                        Kd = np.atleast_2d(ct.acker(Ad, Bd, z))
                    else:
                        raise ValueError(str(err)) from None
                Kd = np.real(Kd)
                E = np.linalg.eigvals(Ad - Bd @ Kd)
                extra = (f"<p>Target z-poles: <span style='font-family:monospace'>{_esc(fmt_clist(z))}"
                         "</span></p>")
        except Exception as err:  # noqa: BLE001
            self._err(self.d_out, err)
            return None
        self.Kd, self.sysd = Kd, sysd
        stable = np.all(np.abs(E) < 1)
        self.d_out.setHtml(
            f"<p>ZOH discretisation at Ts = {ts:g} s ({1 / ts:g} Hz):</p>"
            f"<p style='font-family:monospace'>Ad = {_esc(L.matrix_text(Ad, 6))}<br>"
            f"Bd = {_esc(L.matrix_text(Bd, 6))}</p>" + extra
            + self._gain_html(Kd, "Kd")
            + self._eig_html(f"Closed-loop eig(Ad − Bd Kd) — {'stable' if stable else 'UNSTABLE'}",
                             E, discrete=True, ts=ts))
        self.preview_kind = "disc"
        self.update_preview()
        return Kd, E

    # ------------------------------------------------------------------ preview
    def _x0(self):
        n = self.A.shape[0]
        try:
            x0 = parse_matrix(self.x0.text()).ravel()
        except ValueError:
            x0 = np.zeros(n)
        if len(x0) != n:
            x0 = np.resize(np.concatenate([x0, np.zeros(n)]), n)
        return x0

    def preview_data(self):
        """Closed-loop initial-condition response: (t, x, u, label, discrete)."""
        if self.A is None:
            return None
        n = self.A.shape[0]
        x0 = self._x0()
        tend = None
        if self.p_tend.text().strip():
            try:
                tend = float(self.p_tend.text())
            except ValueError:
                tend = None
        if self.preview_kind == "disc" and self.Kd is not None:
            Ad, Bd, ts = np.asarray(self.sysd.A), np.asarray(self.sysd.B), self.sysd.dt
            E = np.linalg.eigvals(Ad - Bd @ self.Kd)
            sp_ = np.log(np.where(np.abs(E) > 0, E, 1e-300).astype(complex)) / ts
            tend = tend or lp.nice_ceil(lp.auto_time([sp_]))
            N = int(min(200000, max(10, np.ceil(tend / ts))))
            x = np.zeros((n, N + 1))
            x[:, 0] = x0
            u = np.zeros((self.Kd.shape[0], N + 1))
            Acl = Ad - Bd @ self.Kd
            for k in range(N):
                u[:, k] = -self.Kd @ x[:, k]
                x[:, k + 1] = Acl @ x[:, k]
            u[:, N] = -self.Kd @ x[:, N]
            return np.arange(N + 1) * ts, x, u, f"discrete state feedback (Ts = {ts:g} s)", True
        if self.K is None:
            tend = tend or lp.nice_ceil(lp.auto_time([np.linalg.eigvals(self.A)]))
            t = np.linspace(0, tend, 1500)
            r = ct.initial_response(ct.ss(self.A, np.zeros((n, 1)), np.eye(n), np.zeros((n, 1))), t, x0)
            return t, np.asarray(r.outputs).reshape(n, -1), None, "open loop (no controller yet)", False
        Acl = self.A - self.B @ self.K
        use_obs = self.p_obs.isChecked() and self.L is not None
        if use_obs:
            Abig = np.block([[self.A, -self.B @ self.K],
                             [self.L @ self.C, self.A - self.L @ self.C - self.B @ self.K]])
            E = np.linalg.eigvals(Abig)
            X0 = np.concatenate([x0, np.zeros(n)])
        else:
            Abig, E, X0 = Acl, np.linalg.eigvals(Acl), x0
        tend = tend or lp.nice_ceil(lp.auto_time([E]))
        t = np.linspace(0, tend, 2000)
        N = Abig.shape[0]
        r = ct.initial_response(ct.ss(Abig, np.zeros((N, 1)), np.eye(N), np.zeros((N, 1))), t, X0)
        X = np.asarray(r.outputs).reshape(N, -1)
        x = X[:n]
        u = -self.K @ (X[n:] if use_obs else x)
        label = f"{self.K_source} K" + (" with observer" if use_obs else "")
        return t, x, u, label, False

    def update_preview(self):
        fig = self.preview.fig
        fig.clear()
        try:
            data = self.preview_data()
        except Exception as err:  # noqa: BLE001
            self.preview.message(f"Cannot simulate: {err}")
            return
        if data is None:
            self.preview.message("Enter a plant")
            return
        t, x, u, label, disc = data
        ax1, ax2 = fig.subplots(2, 1, sharex=True) if u is not None else (fig.add_subplot(111), None)
        plot = (lambda ax, tt, y, **kw: ax.step(tt, y, where="post", **kw)) if disc else \
            (lambda ax, tt, y, **kw: ax.plot(tt, y, **kw))
        for i in range(x.shape[0]):
            plot(ax1, t, x[i], lw=1.5, label=self.states[i] if i < len(self.states) else f"x{i + 1}")
        ax1.set_ylabel("states x")
        ax1.set_title(f"Initial-condition response: {label}", loc="left")
        lp.style_axes(ax1)
        ax1.legend(loc="upper right", fontsize=8, ncol=max(1, min(4, x.shape[0])))
        if np.nanmax(np.abs(x)) > 1e6:
            ax1.set_ylim(-10, 10)
        if ax2 is not None:
            for j in range(u.shape[0]):
                plot(ax2, t, u[j], lw=1.5, color=lp.C_CL, label=f"u{j + 1} = −K x")
            ax2.set_ylabel("control effort u")
            ax2.set_xlabel("Time [s]")
            lp.style_axes(ax2)
            ax2.legend(loc="upper right", fontsize=8)
        else:
            ax1.set_xlabel("Time [s]")
        ax1.set_xlim(t[0], t[-1])
        self.preview.draw()

    # ------------------------------------------------------------------ insert / export
    def _need_session(self):
        if self.session is None:
            raise RuntimeError("no model to insert into")

    def insert_gain(self, discrete=False):
        K = self.Kd if discrete else self.K
        if K is None or self.session is None:
            self._status("Compute a " + ("discrete " if discrete else "") + "gain first.", error=True)
            return None
        val = -K if self.neg_k.isChecked() else K
        project = self.session.project
        self.session.begin_edit()
        comp = mdl.new_component(project.main, "MatrixGain", _place_pos(project), name="Kd" if discrete else "K")
        comp.params["K"] = L.matrix_text(val, 12)
        self.session.mark_changed()
        sign = "−K (output u = −K·x)" if self.neg_k.isChecked() else "K (subtract its output: u = −K·x)"
        msg = (f"Inserted MatrixGain '{comp.name}' = {sign}; inputs = states "
               f"{', '.join(self.states)}" + (f", sample it at Ts = {self.sysd.dt:g} s" if discrete else ""))
        self.session.message.emit("info", msg)
        self._status(msg)
        return comp

    def insert_observer(self):
        if self.L is None or self.session is None:
            self._status("Compute the observer gain L first.", error=True)
            return None
        Ao, Bo, Co, Do = L.observer_ss(self.A, self.B, self.C, self.L, self.D)
        project = self.session.project
        self.session.begin_edit()
        comp = mdl.new_component(project.main, "StateSpace", _place_pos(project), name="Observer")
        for key, M in zip("ABCD", (Ao, Bo, Co, Do)):
            comp.params[key] = L.matrix_text(M, 12)
        self.session.mark_changed()
        m = self.B.shape[1]
        msg = (f"Inserted observer '{comp.name}': inputs 1..{m} = u, inputs {m + 1}..{Bo.shape[1]} = y; "
               f"outputs = x̂ ({', '.join(self.states)})")
        self.session.message.emit("info", msg)
        self._status(msg)
        return comp

    def matlab_code(self) -> str:
        mm = L.matlab_matrix
        lines = ["% Control design exported from Bondsim", f"% states: {', '.join(self.states)}",
                 f"A = {mm(self.A)};", f"B = {mm(self.B)};", f"C = {mm(self.C)};", f"D = {mm(self.D)};",
                 "sys = ss(A, B, C, D);",
                 "fprintf('controllability rank %d of %d\\n', rank(ctrb(A,B)), size(A,1));",
                 "fprintf('observability rank %d of %d\\n', rank(obsv(A,C)), size(A,1));"]
        try:
            p = parse_poles(self.pp_poles.text())
            lines += [f"p = [{' '.join(fmt_complex(z, 10).replace(' ', '') for z in p)}];",
                      "K_place = place(A, B, p)"]
        except ValueError:
            pass
        try:
            Q, R = self._QR()
            lines += [f"Q = {mm(Q)};", f"R = {mm(R)};", "[K_lqr, P, E] = lqr(A, B, Q, R)"]
        except ValueError:
            pass
        if self.K is not None:
            lines += [f"K = {mm(self.K)};   % Bondsim result ({self.K_source}), u = -K*x",
                      "eig(A - B*K)"]
        if self.L is not None:
            lines += [f"L = {mm(self.L)};   % observer gain", "eig(A - L*C)",
                      "obs = ss(A - L*C, [B - L*D, L], eye(size(A)), zeros(size(A,1), size(B,2)+size(C,1)));"]
        try:
            ts = float(_eval_elem(self.d_ts.text()))
            lines += [f"Ts = {ts:g};", "sysd = c2d(sys, Ts, 'zoh');",
                      "% Kd = dlqr(sysd.A, sysd.B, Q, R)"]
        except ValueError:
            pass
        if self.Kd is not None:
            lines += [f"Kd = {mm(self.Kd)};   % Bondsim discrete gain", "abs(eig(sysd.A - sysd.B*Kd))"]
        return "\n".join(lines) + "\n"

    def export_matlab(self, path=None):
        if self.A is None:
            return None
        if not path:
            start = os.path.join(os.path.dirname(getattr(self.session, "path", None) or ""), "control_design.m")
            path, _f = QFileDialog.getSaveFileName(self, "Export MATLAB script", start, "MATLAB script (*.m)")
            if not path:
                return None
        if not path.endswith(".m"):
            path += ".m"
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(self.matlab_code())
        except OSError as err:
            self._status(f"Could not save {path}: {err}", error=True)
            return None
        self._status(f"Saved {path}")
        return path


__all__ = ["LinearizationDialog", "ControlDesignDialog", "DiscretizeDialog", "parse_matrix",
           "parse_poles", "fmt_vec", "clean_tf"]
