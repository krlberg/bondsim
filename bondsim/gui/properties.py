"""Properties panel: name, parameters and submodel settings of the selection."""
from __future__ import annotations

import json
import os
import re

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFontDatabase, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QFrame, QGridLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea,
                               QSpinBox, QTableWidget, QTableWidgetItem, QToolButton,
                               QVBoxLayout, QWidget)

from .keys import keys
from ..core import library as lib
from ..core import model as mdl
from . import icons
from .diagram import AnnotationItem, ComponentItem, ConnectionItem


def _mono():
    f = QFontDatabase.systemFont(QFontDatabase.FixedFont)
    f.setPointSize(max(f.pointSize(), 11))
    return f


def _small(text: str, wrap=True) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(wrap)
    lab.setStyleSheet("color: palette(placeholder-text); font-size: 11px;")
    lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return lab


def _heading(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setStyleSheet("font-weight: 600; font-size: 14px;")
    lab.setWordWrap(True)
    return lab


class PropertiesPanel(QScrollArea):
    def __init__(self, editor, parent=None):
        super().__init__(parent)
        self.editor = editor
        self.session = editor.session
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMinimumWidth(280)
        self._target = None
        self._shown = None
        self._applying = False
        self.param_editors: dict[str, QWidget] = {}
        self.name_edit: QLineEdit | None = None
        self.body = QWidget()
        self.setWidget(self.body)
        editor.selectionChanged.connect(self.rebuild)
        editor.pathChanged.connect(self.rebuild)
        editor.editRequested.connect(self.focus_parameters)
        self.session.projectChanged.connect(self._project_changed)
        self.session.projectReplaced.connect(self.rebuild)
        self._pending = False
        self.rebuild()

    # ---------------------------------------------------------------- target
    def _find_target(self):
        items = [it for it in self.editor.scene.selectedItems() if hasattr(it, "cid")]
        if len(items) > 1:
            return ("multi", tuple(sorted(it.cid for it in items)))
        if len(items) == 1:
            it = items[0]
            if isinstance(it, ComponentItem):
                return ("comp", it.cid)
            if isinstance(it, ConnectionItem):
                return ("conn", it.cid)
            if isinstance(it, AnnotationItem):
                return ("ann", it.cid)
        if self.editor.current_submodel() is not None:
            return ("here", None)
        return ("main", None)

    def _comp(self) -> mdl.Component | None:
        kind, cid = self._target or (None, None)
        if kind == "comp":
            return self.editor.current_diagram().components.get(cid)
        if kind == "here":
            return self.editor.current_submodel()
        return None

    def _state(self):
        kind, cid = self._target
        dg = self.editor.current_diagram()
        if kind in ("comp", "here"):
            c = self._comp()
            if c is None:
                return None
            d = c.to_json()
            if c.is_submodel:
                d.pop("implementations", None)
                d["impls"] = list(c.implementations)
            return json.dumps(d, sort_keys=True)
        if kind == "conn":
            for cn in dg.connections:
                if cn.id == cid:
                    return json.dumps(cn.to_json(), sort_keys=True)
            return None
        if kind == "ann":
            for a in dg.annotations:
                if a.id == cid:
                    return json.dumps(a.to_json(), sort_keys=True)
            return None
        if kind == "main":
            return json.dumps([self.session.project.description, len(dg.components)])
        return json.dumps(cid)

    def _project_changed(self):
        if self._applying:
            self._shown = self._state() if self._target else None
            return
        if self._target is None:
            return
        tgt = self._find_target()
        if tgt != self._target or self._state() != self._shown:
            if not self._pending:
                self._pending = True
                QTimer.singleShot(0, self._deferred)

    def _deferred(self):
        self._pending = False
        self.rebuild()

    # ---------------------------------------------------------------- build
    def rebuild(self):
        self._target = self._find_target()
        self._shown = self._state()
        self.param_editors = {}
        self.name_edit = None
        old = self.body
        self.body = QWidget()
        self.lay = QVBoxLayout(self.body)
        self.lay.setContentsMargins(10, 8, 10, 10)
        self.lay.setSpacing(8)
        kind, cid = self._target
        if kind in ("comp", "here"):
            comp = self._comp()
            if comp is not None:
                self._build_component(comp, here=(kind == "here"))
        elif kind == "conn":
            self._build_connection(cid)
        elif kind == "ann":
            self._build_annotation(cid)
        elif kind == "multi":
            self._build_multi(cid)
        else:
            self._build_main()
        self.lay.addStretch(1)
        self.takeWidget()
        self.setWidget(self.body)
        old.deleteLater()

    def _apply(self, fn, *args):
        self._applying = True
        try:
            return fn(*args)
        finally:
            self._applying = False

    # --- main -----------------------------------------------------------------
    def _build_main(self):
        dg = self.editor.current_diagram()
        self.lay.addWidget(_heading("Model"))
        self.lay.addWidget(_small(f"{len(dg.components)} components, {len(dg.connections)} connections "
                                  "in the main diagram."))
        self.lay.addWidget(QLabel("Description"))
        ed = QPlainTextEdit(self.session.project.description)
        ed.setPlaceholderText("What does this model describe?")
        ed.setMaximumHeight(110)
        self.lay.addWidget(ed)
        btn = QPushButton("Apply description")
        btn.clicked.connect(lambda: self._set_description(ed.toPlainText()))
        self.lay.addWidget(btn)
        self.lay.addWidget(_small(keys(
            "Select a component to edit its name and parameters.\n\n"
            "• Drag parts from the library (or double-click them).\n"
            "• Drag from a port to another port to connect; a bond points in the drag direction.\n"
            "• Double-click a submodel to open it, Cmd+↑ to go up.\n"
            "• Cmd+R starts the simulator.")))

    def _set_description(self, text):
        if text == self.session.project.description:
            return
        self.editor.push_undo()
        self.session.project.description = text
        self._apply(self.session.mark_changed)

    # --- component ------------------------------------------------------------------
    def _build_component(self, comp: mdl.Component, here=False):
        ct = None
        if not comp.is_submodel:
            try:
                ct = lib.get(comp.type)
            except KeyError:
                ct = None
        head = QHBoxLayout()
        ic = QLabel()
        try:
            ic.setPixmap(icons.type_pixmap(comp.type, 34))
        except Exception:
            pass
        head.addWidget(ic)
        title = _heading(ct.name if ct else ("Submodel" if comp.is_submodel else comp.type))
        head.addWidget(title, 1)
        self.lay.addLayout(head)
        if here:
            self.lay.addWidget(_small("You are inside this submodel. Its parameters can be used by "
                                      "all components in it."))
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        grid.addWidget(QLabel("Name"), 0, 0)
        ne = QLineEdit(comp.name)
        ne.setToolTip("Name used in plots and parameter lists (letters, digits, _)")
        self.name_edit = ne
        if here:
            ne.setReadOnly(True)
            ne.setToolTip("Go up one level to rename this submodel")
        else:
            ne.editingFinished.connect(lambda: self._rename(comp.id, ne))
        grid.addWidget(ne, 0, 1)
        grid.addWidget(QLabel("Type"), 1, 0)
        grid.addWidget(_small(comp.type if not comp.is_submodel else f"Submodel (active: {comp.active})"), 1, 1)
        grid.setColumnStretch(1, 1)
        self.lay.addLayout(grid)
        if ct is not None and ct.desc:
            self.lay.addWidget(_small(ct.desc))
        if comp.type in lib.INTERFACE_TYPES and self.editor.current_submodel() is not None:
            self.lay.addWidget(_small(f"This is a port of submodel '{self.editor.current_submodel().name}'. "
                                      "Its name is the port name seen from outside."))
        if comp.is_submodel:
            self._build_submodel(comp)
        elif ct is not None and ct.params:
            box = QGroupBox("Parameters")
            g = QGridLayout(box)
            g.setHorizontalSpacing(6)
            g.setVerticalSpacing(3)
            row = 0
            for pd in ct.params:
                row = self._param_row(g, row, comp, pd)
            g.setColumnStretch(1, 1)
            self.lay.addWidget(box)
        elif ct is not None:
            self.lay.addWidget(_small("This component has no parameters."))
        if comp.type == "TransferFunction" and not here:
            b = QPushButton("Discretize (s→z)…")
            b.setToolTip("Replace this block by a discrete transfer function")
            b.clicked.connect(lambda: self.discretize(comp.id))
            self.lay.addWidget(b)
        if not here:
            self.lay.addWidget(QLabel("Note"))
            note = QLineEdit(comp.note)
            note.setPlaceholderText("optional remark")
            note.editingFinished.connect(lambda: self._set_note(comp.id, note.text()))
            self.lay.addWidget(note)
        if not comp.is_submodel:
            ports = mdl.port_defs(comp)
            if ports:
                txt = ", ".join(f"{p.name} ({_port_kind(p)})" for p in ports
                                if not (comp.type in lib.INTERFACE_TYPES and p.name == "outer"))
                self.lay.addWidget(_small("Ports: " + txt))

    def _param_row(self, g: QGridLayout, row: int, comp: mdl.Component, pd: lib.ParamDef) -> int:
        cid = comp.id
        val = str(comp.params.get(pd.name, pd.default))
        lab = QLabel(pd.name)
        lab.setToolTip(pd.desc)
        g.addWidget(lab, row, 0, Qt.AlignTop if pd.kind == "code" else Qt.AlignVCenter)
        if pd.kind == "choice":
            w = QComboBox()
            w.addItems([str(c) for c in pd.choices])
            if val not in pd.choices:
                w.addItem(val)
            w.setCurrentText(val)
            w.activated.connect(lambda _i, w=w: self._set_param(cid, pd.name, w.currentText()))
            g.addWidget(w, row, 1, 1, 2)
        elif pd.kind == "file":
            box = QWidget()
            h = QHBoxLayout(box)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(3)
            w = QLineEdit(val)
            w.setPlaceholderText("data file (.csv / .txt)")
            w.editingFinished.connect(lambda w=w: self._set_param(cid, pd.name, w.text().strip()))
            b = QToolButton()
            b.setText("Browse…")
            b.clicked.connect(lambda _=False, w=w: self._browse(cid, pd.name, w))
            h.addWidget(w, 1)
            h.addWidget(b)
            g.addWidget(box, row, 1, 1, 2)
        elif pd.kind == "code":
            w = QPlainTextEdit(val)
            w.setFont(_mono())
            w.setMinimumHeight(220)
            w.setLineWrapMode(QPlainTextEdit.NoWrap)
            g.addWidget(w, row, 1, 1, 2)
            row += 1
            bar = QHBoxLayout()
            ap = QPushButton("Apply")
            ap.setToolTip(keys("Apply the equations (Cmd+Return)"))
            ap.clicked.connect(lambda _=False, w=w: self._set_param(cid, pd.name, w.toPlainText()))
            rv = QPushButton("Revert")
            rv.clicked.connect(lambda _=False, w=w: w.setPlainText(
                str(self._comp().params.get(pd.name, pd.default)) if self._comp() else w.toPlainText()))
            sc = QShortcut(QKeySequence("Ctrl+Return"), w)
            sc.activated.connect(lambda w=w: self._set_param(cid, pd.name, w.toPlainText()))
            bar.addStretch(1)
            bar.addWidget(rv)
            bar.addWidget(ap)
            g.addLayout(bar, row, 1, 1, 2)
        else:
            w = QLineEdit(val)
            w.setPlaceholderText(pd.default)
            if pd.kind == "matrix":
                w.setFont(_mono())
                w.setToolTip(f"{pd.desc}\nMatrix: [a b; c d], rows separated by ';'")
            else:
                w.setToolTip(pd.desc + ("\nYou can type an expression, e.g. 2*pi*50 or a global "
                                        "parameter name" if pd.kind == "real" else ""))
            w.editingFinished.connect(lambda w=w: self._set_param(cid, pd.name, w.text().strip() or pd.default))
            g.addWidget(w, row, 1)
            g.addWidget(_small(pd.unit, wrap=False), row, 2)
        self.param_editors[pd.name] = w
        row += 1
        if pd.desc and pd.kind != "code":
            g.addWidget(_small(pd.desc), row, 1, 1, 2)
            row += 1
        return row

    def _rename(self, cid, edit: QLineEdit):
        comp = self.editor.current_diagram().components.get(cid)
        if comp is None or edit.text().strip() == comp.name:
            return
        ok = self._apply(self.editor.rename_component, comp, edit.text())
        if not ok:
            edit.setText(comp.name)
            edit.setStyleSheet("border: 1px solid #d0021b;")
            QTimer.singleShot(1500, lambda: edit.setStyleSheet("") if edit else None)

    def _set_param(self, cid, name, text):
        comp = self.editor.current_diagram().components.get(cid)
        if comp is None or comp.params.get(name) == text:
            return
        before = [p.name for p in mdl.port_defs(comp)]
        self._apply(self.editor.set_param, comp, name, text)
        after = [p.name for p in mdl.port_defs(comp)]
        if before != after:
            QTimer.singleShot(0, self.rebuild)

    def _set_note(self, cid, text):
        comp = self.editor.current_diagram().components.get(cid)
        if comp is not None:
            self._apply(self.editor.set_note, comp, text)

    def _browse(self, cid, name, edit: QLineEdit):
        base = os.path.dirname(self.session.project.path) if self.session.project.path else os.getcwd()
        fn, _ = QFileDialog.getOpenFileName(self, "Select data file", base,
                                            "Data files (*.csv *.txt *.dat *.tsv);;All files (*)")
        if not fn:
            return
        fn = relative_to_model(fn, self.session.project.path)
        edit.setText(fn)
        self._set_param(cid, name, fn)

    def focus_parameters(self, cid=None):
        if self.param_editors:
            w = next(iter(self.param_editors.values()))
        else:
            w = self.name_edit
        if w is not None:
            w.setFocus(Qt.OtherFocusReason)
            if isinstance(w, QLineEdit):
                w.selectAll()

    # --- discretize -----------------------------------------------------------------
    def discretize(self, cid):
        comp = self.editor.current_diagram().components.get(cid)
        if comp is None:
            return
        try:
            from .linwindow import DiscretizeDialog
        except ImportError:
            QMessageBox.information(self, "Discretize",
                                    "The s→z converter is not available in this installation.")
            return
        dlg = DiscretizeDialog(self, num=comp.params.get("numerator", "[1]"),
                               den=comp.params.get("denominator", "[1 1]"))
        if dlg.exec():
            res = dlg.result()
            if isinstance(res, dict):
                self._apply(self.editor.discretize_block, comp, res)
                QTimer.singleShot(0, self.rebuild)

    # --- submodel -----------------------------------------------------------------
    def _build_submodel(self, comp: mdl.Component):
        # parameters
        box = QGroupBox("Parameters")
        v = QVBoxLayout(box)
        tbl = QTableWidget(0, 4)
        tbl.setHorizontalHeaderLabels(["Name", "Value", "Unit", "Description"])
        tbl.verticalHeader().setVisible(False)
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        tbl.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        tbl.verticalHeader().setDefaultSectionSize(24)
        for name, value in comp.params.items():
            meta = comp.param_meta.get(name, {})
            self._add_param_row(tbl, name, value, meta.get("unit", ""), meta.get("desc", ""))
        tbl.setFixedHeight(min(200, 30 + 24 * max(2, len(comp.params) + 1)))
        self.sub_table = tbl
        tbl.itemChanged.connect(lambda _it: self._sub_params_from_table(comp.id))
        v.addWidget(tbl)
        bar = QHBoxLayout()
        add = QPushButton("Add")
        rem = QPushButton("Remove")
        add.clicked.connect(lambda: self._add_sub_param(comp.id))
        rem.clicked.connect(lambda: self._remove_sub_param(comp.id))
        bar.addWidget(add)
        bar.addWidget(rem)
        bar.addStretch(1)
        v.addLayout(bar)
        v.addWidget(_small("Parameters of a submodel can be used by name in all components inside it."))
        self.lay.addWidget(box)
        # implementations
        ib = QGroupBox("Implementations")
        iv = QVBoxLayout(ib)
        lst = QListWidget()
        lst.setFixedHeight(min(110, 10 + 22 * max(2, len(comp.implementations))))
        for name in comp.implementations:
            it = QListWidgetItem(name + ("   (active)" if name == comp.active else ""))
            it.setData(Qt.UserRole, name)
            if name == comp.active:
                f = it.font()
                f.setBold(True)
                it.setFont(f)
            lst.addItem(it)
        lst.itemDoubleClicked.connect(lambda it: self._apply(self.editor.set_implementation, self._sub(comp.id),
                                                             it.data(Qt.UserRole)))
        self.impl_list = lst
        iv.addWidget(lst)
        bar = QGridLayout()
        for i, (text, fn) in enumerate((("Set Active", self._impl_activate), ("Add…", self._impl_add),
                                        ("Rename…", self._impl_rename), ("Delete", self._impl_delete))):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, fn=fn: fn(comp.id))
            bar.addWidget(b, i // 2, i % 2)
        iv.addLayout(bar)
        iv.addWidget(_small("Add copies the active implementation. The active one is simulated."))
        self.lay.addWidget(ib)
        # ports
        pb = QGroupBox("Ports")
        pv = QVBoxLayout(pb)
        ports = mdl.submodel_ports(comp)
        if not ports:
            pv.addWidget(_small("No ports yet. Open the submodel and add interface ports "
                                "(library › Interface)."))
        else:
            pt = QTableWidget(len(ports), 3)
            pt.setHorizontalHeaderLabels(["Port", "Kind", "Side"])
            pt.verticalHeader().setVisible(False)
            pt.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
            pt.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            pt.verticalHeader().setDefaultSectionSize(30)
            pt.setEditTriggers(QAbstractItemView.NoEditTriggers)
            for i, p in enumerate(ports):
                pt.setItem(i, 0, QTableWidgetItem(p.name))
                pt.setItem(i, 1, QTableWidgetItem(_port_kind(p)))
                cb = QComboBox()
                cb.addItems(["left", "right", "top", "bottom"])
                cb.setCurrentText(p.side)
                cb.activated.connect(lambda _i, cb=cb, n=p.name: self._apply(
                    self.editor.set_port_side, self._sub(comp.id), n, cb.currentText()))
                pt.setCellWidget(i, 2, cb)
            pt.setFixedHeight(32 + 30 * min(len(ports), 6))
            pv.addWidget(pt)
        self.lay.addWidget(pb)
        if self._target[0] != "here":
            b = QPushButton("Open Submodel")
            b.clicked.connect(lambda: self.editor.enter_submodel(comp.id))
            self.lay.addWidget(b)

    def _sub(self, cid) -> mdl.Component | None:
        c = self._comp()
        if c is not None and c.id == cid:
            return c
        return self.editor.current_diagram().components.get(cid)

    @staticmethod
    def _add_param_row(tbl, name, value, unit, desc):
        r = tbl.rowCount()
        tbl.blockSignals(True)
        tbl.insertRow(r)
        for c, t in enumerate((name, value, unit, desc)):
            tbl.setItem(r, c, QTableWidgetItem(str(t)))
        tbl.blockSignals(False)

    def table_rows(self) -> list[dict]:
        tbl = self.sub_table
        rows = []
        for r in range(tbl.rowCount()):
            vals = [(tbl.item(r, c).text() if tbl.item(r, c) else "") for c in range(4)]
            rows.append(dict(zip(("name", "value", "unit", "desc"), vals)))
        return rows

    def _sub_params_from_table(self, cid):
        comp = self._sub(cid)
        if comp is None:
            return
        self._apply_sub_rows(comp, self.table_rows())

    def _apply_sub_rows(self, comp, rows) -> bool:
        """Validate the parameter rows of a submodel and store them (False: invalid, kept in the table)."""
        bad = [r["name"] for r in rows if r["name"].strip() and not re.fullmatch(r"[A-Za-z_]\w*", r["name"].strip())]
        if bad:
            self.editor.statusMessage.emit(f"Invalid parameter name '{bad[0]}'")
            return False
        names = [r["name"].strip() for r in rows if r["name"].strip()]
        dup = next((n for n in names if names.count(n) > 1), None)
        if dup:     # would silently merge two rows into one parameter
            self.editor.statusMessage.emit(f"Parameter '{dup}' is defined twice")
            return False
        self._apply(self.editor.set_submodel_params, comp, rows)
        return True

    def _add_sub_param(self, cid):
        comp = self._sub(cid)
        if comp is None:
            return
        rows = self.table_rows()
        taken = set(comp.params) | {r["name"].strip() for r in rows}
        i = 1
        while f"p{i}" in taken:
            i += 1
        rows.append({"name": f"p{i}", "value": "1", "unit": "", "desc": ""})
        if self._apply_sub_rows(comp, rows):
            self.rebuild()

    def _remove_sub_param(self, cid):
        comp = self._sub(cid)
        if comp is None:
            return
        r = self.sub_table.currentRow()
        if r < 0:
            return
        rows = self.table_rows()
        del rows[r]
        if self._apply_sub_rows(comp, rows):
            self.rebuild()

    def _selected_impl(self):
        it = self.impl_list.currentItem()
        return it.data(Qt.UserRole) if it else None

    def _impl_activate(self, cid):
        name = self._selected_impl()
        comp = self._sub(cid)
        if name and comp is not None:
            self._apply(self.editor.set_implementation, comp, name)
            self.rebuild()

    def _impl_add(self, cid):
        comp = self._sub(cid)
        if comp is None:
            return
        i = 2
        while f"impl{i}" in comp.implementations:
            i += 1
        name, ok = QInputDialog.getText(self, "Add Implementation",
                                        f"Name of the new implementation (a copy of '{comp.active}'):",
                                        text=f"impl{i}")
        if ok and name.strip():
            self._apply(self.editor.add_implementation, comp, name.strip())
            self.rebuild()

    def _impl_rename(self, cid):
        comp = self._sub(cid)
        old = self._selected_impl() or (comp.active if comp else None)
        if comp is None or not old:
            return
        name, ok = QInputDialog.getText(self, "Rename Implementation", "New name:", text=old)
        if ok:
            self._apply(self.editor.rename_implementation, comp, old, name)
            self.rebuild()

    def _impl_delete(self, cid):
        comp = self._sub(cid)
        name = self._selected_impl()
        if comp is None or not name:
            return
        if QMessageBox.question(self, "Delete Implementation",
                                f"Delete implementation '{name}' of {comp.name}?") != QMessageBox.Yes:
            return
        self._apply(self.editor.delete_implementation, comp, name)
        self.rebuild()

    # --- connection / annotation / multi -----------------------------------------
    def _build_connection(self, cid):
        dg = self.editor.current_diagram()
        cn = next((c for c in dg.connections if c.id == cid), None)
        if cn is None:
            return
        kind = mdl.connection_kind(dg, cn) if cn.src[0] in dg.components else "?"
        title = {"signal": "Signal", "bond": "Bond", "term": "Connection"}.get(kind, "Connection")
        self.lay.addWidget(_heading(title))

        def nm(end):
            c = dg.components.get(end[0])
            return f"{c.name if c else '?'}.{end[1]}"
        self.lay.addWidget(QLabel(f"{nm(cn.src)}  →  {nm(cn.dst)}"))
        if kind == "bond":
            self.lay.addWidget(_small("Positive power flows in the direction of the half arrow "
                                      "(the direction you dragged)."))
        self.lay.addWidget(_small(f"{len(cn.points)} bend point(s). Shift-click the line to add one, "
                                  "drag to move, double-click to remove."))
        h = QHBoxLayout()
        s = QPushButton("Straighten")
        s.setEnabled(bool(cn.points))
        s.clicked.connect(lambda: self.editor.straighten(cn))
        d = QPushButton("Delete")
        d.clicked.connect(self.editor.delete_selected)
        h.addWidget(s)
        h.addWidget(d)
        h.addStretch(1)
        self.lay.addLayout(h)

    def _build_annotation(self, cid):
        dg = self.editor.current_diagram()
        ann = next((a for a in dg.annotations if a.id == cid), None)
        if ann is None:
            return
        self.lay.addWidget(_heading("Text"))
        ed = QPlainTextEdit(ann.text)
        ed.setMaximumHeight(120)
        self.lay.addWidget(ed)
        h = QHBoxLayout()
        h.addWidget(QLabel("Size"))
        sp = QSpinBox()
        sp.setRange(6, 48)
        sp.setValue(int(ann.size))
        h.addWidget(sp)
        h.addStretch(1)
        ap = QPushButton("Apply")
        h.addWidget(ap)
        self.lay.addLayout(h)

        def apply():
            if ed.toPlainText() == ann.text and sp.value() == int(ann.size):
                return
            self.editor.push_undo()
            ann.text = ed.toPlainText()
            ann.size = float(sp.value())
            self._apply(self.session.mark_changed)
        ap.clicked.connect(apply)

    def _build_multi(self, ids):
        self.lay.addWidget(_heading(f"{len(ids)} items selected"))
        for text, fn in (("Rotate 90°", self.editor.rotate_selected), ("Flip", self.editor.flip_selected),
                         ("Implode (make submodel)", self.editor.implode_selected),
                         ("Delete", self.editor.delete_selected)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, fn=fn: fn())
            self.lay.addWidget(b)


def _port_kind(p) -> str:
    if p.kind == "in":
        return "signal in"
    if p.kind == "out":
        return "signal out"
    if p.kind in ("bond", "junction"):
        return "bond"
    return p.domain or "terminal"


def relative_to_model(path: str, model_path: str | None) -> str:
    """Path relative to the model file's folder when possible."""
    if not model_path:
        return path
    try:
        rel = os.path.relpath(path, os.path.dirname(os.path.abspath(model_path)))
    except ValueError:
        return path
    if rel.count(".." + os.sep) > 3:
        return path
    return rel
