"""Dialog: export a model or controller submodel as C/C++ code."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton, QSplitter,
                               QTabWidget, QVBoxLayout, QWidget)

from ..core import model as mdl
from ..core.codegen_c import export_c, write
from ..core.compiler import compile_project  # noqa: F401
from .workers import run_in_thread

NOTE = ("The code is plain C99 (plus a C++ wrapper and a Makefile) that you can compile anywhere, "
        "e.g. on a Raspberry Pi or another embedded Linux board. Bondsim does not upload it to a target; "
        "integrate it into your own program or real-time framework.")


class CodeExportDialog(QDialog):
    def __init__(self, session, parent=None, path=None):
        super().__init__(parent)
        self.session = session
        self.setWindowTitle("Export C/C++ Code")
        self.resize(1000, 700)
        self._result = None
        self._worker = None

        self.scope = QComboBox()
        self.scope.addItem("Whole model", None)
        for p, c, _dg in mdl.walk(session.project.main):
            if c.is_submodel:
                self.scope.addItem(f"Submodel {p}", p)
        if path:
            i = self.scope.findData(path)
            if i >= 0:
                self.scope.setCurrentIndex(i)
        self.name = QLineEdit("controller" if path else "model")
        self.max_step = QDoubleSpinBox()
        self.max_step.setDecimals(6)
        self.max_step.setRange(1e-6, 1.0)
        self.max_step.setSingleStep(1e-4)
        self.max_step.setValue(float(session.settings().get("step", 1e-3)))
        self.max_step.setSuffix(" s")
        self.outputs = QListWidget()
        self.outputs.setSelectionMode(QListWidget.ExtendedSelection)
        self.outputs.setToolTip("For the whole model: tick the variables the code should output.\n"
                                "For a submodel: its signal output ports are used.")
        form = QFormLayout()
        form.addRow("Export", self.scope)
        form.addRow("Name (C identifier)", self.name)
        form.addRow("Max. integration step", self.max_step)
        form.addRow("Outputs", self.outputs)
        gen = QPushButton("Generate")
        gen.clicked.connect(self.generate)
        note = QLabel(NOTE)
        note.setWordWrap(True)
        note.setStyleSheet("color: #555;")
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addLayout(form)
        lv.addWidget(gen)
        lv.addWidget(note)
        self.tabs = QTabWidget()
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(140)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.addWidget(self.tabs, 1)
        rv.addWidget(self.log)
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([330, 670])
        btns = QDialogButtonBox()
        self.save_btn = btns.addButton("Save Files…", QDialogButtonBox.AcceptRole)
        self.test_btn = btns.addButton("Save, Build && Run Test…", QDialogButtonBox.ActionRole)
        btns.addButton(QDialogButtonBox.Close)
        self.save_btn.clicked.disconnect()
        self.save_btn.clicked.connect(self.save)
        self.test_btn.clicked.connect(self.save_and_test)
        btns.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(split, 1)
        lay.addWidget(btns)
        self.scope.currentIndexChanged.connect(self._fill_outputs)
        self._fill_outputs()
        # code generated earlier is stale once the settings or the model change
        self.scope.currentIndexChanged.connect(self._invalidate)
        self.name.textChanged.connect(self._invalidate)
        self.max_step.valueChanged.connect(self._invalidate)
        self.outputs.itemChanged.connect(self._invalidate)
        session.projectChanged.connect(self._invalidate)
        session.projectReplaced.connect(self._invalidate)

    def _invalidate(self, *_):
        self._result = None

    def _fill_outputs(self):
        self.outputs.clear()
        if self.scope.currentData() is not None:
            self.outputs.setEnabled(False)
            return
        self.outputs.setEnabled(True)
        try:
            cm = self.session.compile()
        except Exception as err:  # noqa: BLE001 - CompileError or an unexpected compiler failure
            self.log.setPlainText(str(err))
            return
        for n in cm.obs_names:
            it = QListWidgetItem(n)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if n in cm.state_names else Qt.Unchecked)
            self.outputs.addItem(it)

    def _chosen_outputs(self):
        if self.scope.currentData() is not None:
            return None
        outs = [self.outputs.item(i).text() for i in range(self.outputs.count())
                if self.outputs.item(i).checkState() == Qt.Checked]
        return outs or None

    def generate(self):
        try:
            self._result = export_c(self.session.project, self.name.text().strip() or "model",
                                    self.scope.currentData(), self._chosen_outputs(), self.max_step.value())
        except Exception as err:  # noqa: BLE001 - CompileError or an unexpected compiler failure
            self._result = None
            self.log.setPlainText(f"Error: {err}")
            return False
        self.tabs.clear()
        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        for fn, text in self._result.files.items():
            ed = QPlainTextEdit(text)
            ed.setReadOnly(True)
            ed.setFont(mono)
            self.tabs.addTab(ed, fn)
        r = self._result
        msg = [f"Generated {len(r.files)} files.", f"Inputs:  {', '.join(r.inputs) or 'none'}",
               f"Outputs: {', '.join(r.outputs) or 'none'}"]
        msg += [f"Warning: {w}" for w in r.warnings]
        self.log.setPlainText("\n".join(msg))
        return True

    def _choose_folder(self):
        if self._result is None and not self.generate():
            return None
        base = os.path.dirname(self.session.project.path) if self.session.project.path else os.path.expanduser("~")
        folder = QFileDialog.getExistingDirectory(self, "Folder for the generated code", base)
        if not folder:
            return None
        try:
            return write(self._result, os.path.join(folder, self._result.name))
        except OSError as err:
            self.log.appendPlainText(f"Error: could not save to {folder}: {err}")
            QMessageBox.warning(self, "Export C/C++ Code", f"Could not save the files to {folder}:\n{err}")
            return None

    def save(self):
        folder = self._choose_folder()
        if folder:
            self.log.appendPlainText(f"Saved to {folder}")

    def save_and_test(self):
        folder = self._choose_folder()
        if not folder:
            return
        make = shutil.which("make") or shutil.which("mingw32-make")
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if make is None or cc is None:
            QMessageBox.warning(self, "Build", "'make' and a C compiler were not found. Install the Xcode "
                                "command line tools (macOS), build-essential (Linux) or MSYS2/MinGW (Windows).")
            return
        name = self._result.name
        t_end = float(self.session.settings().get("t_end", 1.0))

        def job(progress, cancelled):
            b = subprocess.run([make, "-s", f"CC={cc}"], cwd=folder, capture_output=True, text=True)
            if b.returncode:
                return f"Build failed:\n{b.stdout}{b.stderr}"
            r = subprocess.run([os.path.join(folder, f"{name}_test" + (".exe" if sys.platform == "win32" else "")), str(t_end), "0.01"], cwd=folder,
                               capture_output=True, text=True, timeout=120)
            with open(os.path.join(folder, "test_output.csv"), "w") as fh:
                fh.write(r.stdout)
            lines = r.stdout.splitlines()
            head = "\n".join(lines[:6] + (["…"] if len(lines) > 8 else []) + lines[-2:])
            return f"Built and ran {name}_test (t_end={t_end:g}, dt=0.01).\nOutput saved to test_output.csv:\n{head}"

        self.log.appendPlainText("Building…")
        self._worker = run_in_thread(self, job, on_done=lambda s: self.log.appendPlainText(s),
                                     on_error=lambda e: self.log.appendPlainText(f"Error: {e}"))
