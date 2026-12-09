"""Rendered LaTeX with copyable source (for Overleaf and other LaTeX editors).

The preview is drawn with matplotlib's mathtext (Computer Modern font); the source box
holds the exact LaTeX that the Copy buttons put on the clipboard.
"""
from __future__ import annotations

import io

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit,
                               QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget)

from ..core.latex import document
from .dialogs import mono_font


def render_math(tex: str, dpi: int = 200, size: float = 15) -> QPixmap | None:
    """One equation (without $...$) as a pixmap, or None if mathtext cannot draw it.
    The pixmap is drawn at 2x for sharp text (device pixel ratio 2)."""
    import matplotlib
    from matplotlib import mathtext
    from matplotlib.font_manager import FontProperties
    buf = io.BytesIO()
    try:
        with matplotlib.rc_context({"mathtext.fontset": "cm"}):
            mathtext.math_to_image(f"${tex}$", buf, dpi=dpi, format="png", prop=FontProperties(size=size))
    except Exception:  # noqa: BLE001 - shown as source text instead
        return None
    pm = QPixmap()
    pm.loadFromData(buf.getvalue(), "PNG")
    pm.setDevicePixelRatio(2.0)
    return pm


class _Bracket(QWidget):
    """A square bracket as tall as the matrix next to it."""

    def __init__(self, left: bool, parent=None):
        super().__init__(parent)
        self.left = left
        self.setFixedWidth(7)

    def sizeHint(self):
        return QSize(7, 20)

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setPen(QPen(QColor("#222"), 1.4))
        h, w = self.height() - 1, self.width() - 1
        x = 1 if self.left else w - 1
        tip = w - 1 if self.left else 1
        p.drawLine(x, 1, x, h)
        p.drawLine(x, 1, tip, 1)
        p.drawLine(x, h, tip, h)


class LatexView(QWidget):
    """Preview of equations plus their LaTeX source and copy buttons.

    ``set_content(preview_lines, source, legend)``: ``preview_lines`` are single
    equations for the preview, ``source`` the LaTeX block to copy, ``legend`` the
    symbol legend (LaTeX comments, optional).
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._source = ""
        self._legend = ""
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Vertical)
        lay.addWidget(split, 1)
        self.preview = QWidget()
        self.preview.setStyleSheet("background: white;")
        self.pv_lay = QVBoxLayout(self.preview)
        self.pv_lay.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.pv_lay.setSpacing(10)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.preview)
        split.addWidget(scroll)
        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(0, 4, 0, 0)
        bl.addWidget(QLabel("LaTeX (paste into Overleaf; needs \\usepackage{amsmath}):"))
        self.source = QPlainTextEdit()
        self.source.setReadOnly(True)
        self.source.setFont(mono_font())
        self.source.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        bl.addWidget(self.source, 1)
        bar = QHBoxLayout()
        self.legend_box = QCheckBox("Include symbol legend")
        self.legend_box.setToolTip("Add a comment line per symbol: which model variable or parameter "
                                   "it stands for, and its value")
        self.legend_box.toggled.connect(self._update_source)
        bar.addWidget(self.legend_box)
        bar.addStretch(1)
        self.b_copy = QPushButton("Copy LaTeX")
        self.b_copy.setToolTip("Copy the equations, ready to paste into a LaTeX document")
        self.b_copy.clicked.connect(self.copy)
        self.b_doc = QPushButton("Copy as Document")
        self.b_doc.setToolTip("Copy a complete, compilable LaTeX document (e.g. a new Overleaf project)")
        self.b_doc.clicked.connect(self.copy_document)
        bar.addWidget(self.b_copy)
        bar.addWidget(self.b_doc)
        bl.addLayout(bar)
        split.addWidget(bottom)
        split.setSizes([360, 200])

    # -- content ----------------------------------------------------------------
    def _clear_preview(self):
        while self.pv_lay.count():
            it = self.pv_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def set_message(self, text: str):
        self._clear_preview()
        lab = QLabel(text)
        lab.setWordWrap(True)
        lab.setStyleSheet("color: #555;")
        self.pv_lay.addWidget(lab)
        self._source, self._legend = "", ""
        self._update_source()
        for b in (self.b_copy, self.b_doc):
            b.setEnabled(False)

    def set_content(self, items: list, source: str, legend: str = ""):
        """``items``: equations (LaTeX strings) or ("heading", text) tuples."""
        self._clear_preview()
        for it in items:
            if isinstance(it, tuple) and it[0] == "matrix":
                self.pv_lay.addWidget(self._matrix_widget(it[1], it[2]))
                continue
            if isinstance(it, tuple):
                lab = QLabel(f"<b>{it[1]}</b>")
                lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
                self.pv_lay.addWidget(lab)
                continue
            pm = render_math(it)
            lab = QLabel()
            if pm is not None and not pm.isNull():
                lab.setPixmap(pm)
            else:
                lab.setText(it)
                lab.setFont(mono_font())
                lab.setWordWrap(True)
            lab.setToolTip(it)
            self.pv_lay.addWidget(lab)
        self._source, self._legend = source, legend
        self._update_source()
        for b in (self.b_copy, self.b_doc):
            b.setEnabled(bool(source))

    def _math_label(self, tex: str) -> QLabel:
        lab = QLabel()
        pm = render_math(tex)
        if pm is not None and not pm.isNull():
            lab.setPixmap(pm)
        else:
            lab.setText(tex)
            lab.setFont(mono_font())
        lab.setToolTip(tex)
        return lab

    def _matrix_widget(self, name_tex: str, rows: list) -> QWidget:
        """``name = [entries]`` drawn as a bracketed grid of rendered entries."""
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(2)
        h.addWidget(self._math_label(f"{name_tex} ="))
        box = QWidget()
        g = QGridLayout(box)
        g.setHorizontalSpacing(18)
        g.setVerticalSpacing(6)
        g.setContentsMargins(8, 4, 8, 4)
        if not rows or not rows[0]:
            g.addWidget(QLabel(" "), 0, 0)
        for i, r in enumerate(rows):
            for j, e in enumerate(r):
                g.addWidget(self._math_label(e), i, j, Qt.AlignCenter)
        h.addWidget(_Bracket(True))
        h.addWidget(box)
        h.addWidget(_Bracket(False))
        h.addStretch(1)
        return w

    def latex(self) -> str:
        if self.legend_box.isChecked() and self._legend:
            return self._legend + "\n" + self._source
        return self._source

    def _update_source(self):
        self.source.setPlainText(self.latex())

    def copy(self):
        QGuiApplication.clipboard().setText(self.latex())

    def copy_document(self):
        QGuiApplication.clipboard().setText(document(self.latex()))
