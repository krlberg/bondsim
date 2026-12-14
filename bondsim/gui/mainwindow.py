"""Main window: menus, toolbar, library / properties / messages docks and the editor."""
from __future__ import annotations

import os
import re
from pathlib import Path

from PySide6.QtCore import QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import (QDockWidget, QFileDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow,
                               QMessageBox, QStyle, QToolBar)

from .. import __version__
from .diagram import DiagramEditor
from .librarypanel import LibraryPanel
from .properties import PropertiesPanel
from .session import Session

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples"
MAX_RECENT = 10


def app_settings() -> QSettings:
    ini = os.environ.get("BONDSIM_SETTINGS")
    if ini:
        return QSettings(ini, QSettings.IniFormat)
    return QSettings("Bondsim", "Bondsim")


def glyph_icon(text: str, color="#2b3a55", size=32, bold=False) -> QIcon:
    pm = QPixmap(size * 2, size * 2)
    pm.setDevicePixelRatio(2)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    f = QFont()
    f.setPixelSize(int(size * 0.72))
    f.setBold(bold)
    p.setFont(f)
    p.setPen(QColor(color))
    p.drawText(pm.rect().adjusted(0, 0, -size, -size), Qt.AlignCenter, text)
    p.end()
    return QIcon(pm)


class MessagesPanel(QListWidget):
    """Compiler / editor messages.  Clicking an error with a component path selects it."""

    COLORS = {"error": QColor("#c0392b"), "warning": QColor("#b9770e"), "info": QColor("#2e4053")}

    def __init__(self, editor, parent=None):
        super().__init__(parent)
        self.editor = editor
        self.setAlternatingRowColors(True)
        self.setWordWrap(True)
        self.itemClicked.connect(self._clicked)
        self.setToolTip("Click a message that starts with a component path to show that component")

    def add(self, level: str, text: str):
        style = self.style()
        icon = {"error": style.standardIcon(QStyle.SP_MessageBoxCritical),
                "warning": style.standardIcon(QStyle.SP_MessageBoxWarning)}.get(
            level, style.standardIcon(QStyle.SP_MessageBoxInformation))
        it = QListWidgetItem(icon, text)
        it.setForeground(self.COLORS.get(level, self.COLORS["info"]))
        it.setData(Qt.UserRole, level)
        self.addItem(it)
        while self.count() > 300:
            self.takeItem(0)
        self.scrollToBottom()

    @staticmethod
    def path_of(text: str) -> str | None:
        m = re.match(r"\s*([A-Za-z_][\w]*(?:\.[A-Za-z_]\w*)*)\s*:", text)
        return m.group(1) if m else None

    def _clicked(self, it):
        p = self.path_of(it.text())
        if p:
            self.editor.locate_path(p)


class MainWindow(QMainWindow):
    def __init__(self, session: Session | None = None, path: str | None = None):
        super().__init__()
        self.session = session or Session()
        self.settings = app_settings()
        self._sim = None
        self._windows: list = []
        self.setWindowTitle("Bondsim")
        self.resize(1400, 900)
        self.setDocumentMode(True)
        self.setUnifiedTitleAndToolBarOnMac(True)

        self.editor = DiagramEditor(self.session, self)
        self.setCentralWidget(self.editor)
        self.library = LibraryPanel()
        self.library.insertRequested.connect(lambda key: (self.editor.add_component(key),
                                                          self.editor.view.setFocus()))
        self.properties = PropertiesPanel(self.editor)
        self.messages = MessagesPanel(self.editor)

        self.lib_dock = self._dock("Library", self.library, Qt.LeftDockWidgetArea)
        self.prop_dock = self._dock("Properties", self.properties, Qt.RightDockWidgetArea)
        self.msg_dock = self._dock("Messages", self.messages, Qt.BottomDockWidgetArea)
        self.resizeDocks([self.lib_dock, self.prop_dock], [250, 330], Qt.Horizontal)
        self.resizeDocks([self.msg_dock], [110], Qt.Vertical)

        self._make_actions()
        self._make_menus()
        self._make_toolbar()
        self.zoom_label = QLabel("100%")
        self.path_label = QLabel("")
        self.statusBar().addPermanentWidget(self.path_label)
        self.statusBar().addPermanentWidget(self.zoom_label)

        s = self.session
        s.projectChanged.connect(self._update_title)
        s.projectReplaced.connect(self._update_title)
        s.dirtyChanged.connect(self._update_title)
        s.message.connect(self._message)
        self.editor.statusMessage.connect(lambda t: self.statusBar().showMessage(t, 6000))
        self.editor.undoChanged.connect(self._update_actions)
        self.editor.pathChanged.connect(self._update_actions)
        self.editor.selectionChanged.connect(self._update_actions)
        self.editor.view.zoomChanged.connect(lambda z: self.zoom_label.setText(f"{z * 100:.0f}%"))
        self._update_title()
        self._update_actions()
        geo, state = self.settings.value("geometry"), self.settings.value("windowState")
        if geo is not None:
            self.restoreGeometry(geo)
        if state is not None:
            self.restoreState(state)
        if path:
            self.open_file(path)
        else:
            QTimer.singleShot(0, self.editor.view.fit)
        self.statusBar().showMessage("Drag components from the library onto the diagram. "
                                     "Help › Quick Guide explains the basics.", 10000)

    # ------------------------------------------------------------------ setup
    def _dock(self, title, widget, area):
        d = QDockWidget(title, self)
        d.setObjectName(title)
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable
                      | QDockWidget.DockWidgetClosable)
        self.addDockWidget(area, d)
        return d

    def _act(self, text, slot, shortcut=None, tip=None, icon=None):
        a = QAction(text, self)
        if shortcut is not None:
            if isinstance(shortcut, (list, tuple)):
                seqs, seen = [], set()
                for sc in shortcut:
                    for q in (QKeySequence.keyBindings(sc) if isinstance(sc, QKeySequence.StandardKey)
                              else [QKeySequence(sc)]):
                        if q.toString() and q.toString() not in seen:
                            seen.add(q.toString())
                            seqs.append(q)
                a.setShortcuts(seqs)
            else:
                a.setShortcut(QKeySequence(shortcut))
        if tip:
            a.setStatusTip(tip)
            a.setToolTip(tip)
        if icon is not None:
            a.setIcon(icon)
        a.triggered.connect(lambda _=False: slot())
        self.addAction(a)
        return a

    def _make_actions(self):
        st = self.style()
        ed = self.editor
        A = self._act
        K = QKeySequence
        self.a_new = A("&New", self.new_file, K.New, "New empty model", st.standardIcon(QStyle.SP_FileIcon))
        self.a_open = A("&Open…", self.open_dialog, K.Open, "Open a model",
                        st.standardIcon(QStyle.SP_DirOpenIcon))
        self.a_save = A("&Save", self.save, K.Save, "Save the model", st.standardIcon(QStyle.SP_DialogSaveButton))
        self.a_save_as = A("Save &As…", self.save_as, K.SaveAs)
        self.a_import = A("Import 20-sim Model…", self.import_dialog, None,
                          "Open a 20-sim .emx/.emz model as a new Bondsim model")
        self.a_export_emx = A("Export as 20-sim Model…", self.export_20sim, None,
                              "Save the model as a 20-sim .emx file")
        self.a_export_img = A("Export Diagram Image…", self.export_image, None,
                              "Save the current diagram as PNG, SVG or PDF")
        self.a_quit = A("&Quit", self.close, K.Quit)
        self.a_quit.setMenuRole(QAction.QuitRole)

        self.a_undo = A("&Undo", ed.undo, K.Undo, "Undo", glyph_icon("↶"))
        self.a_redo = A("&Redo", ed.redo, [K.Redo, "Ctrl+Shift+Z"], "Redo", glyph_icon("↷"))
        self.a_cut = A("Cu&t", ed.cut_selected, K.Cut)
        self.a_copy = A("&Copy", ed.copy_selected, K.Copy)
        self.a_paste = A("&Paste", ed.paste, K.Paste)
        self.a_dup = A("&Duplicate", ed.duplicate, "Ctrl+D")
        self.a_delete = A("De&lete", ed.delete_selected, [K.Delete, "Backspace"])
        self.a_select_all = A("Select &All", ed.select_all, K.SelectAll)
        self.a_rotate = A("&Rotate 90°", ed.rotate_selected, "Ctrl+T", "Rotate the selection 90°",
                          glyph_icon("⟳"))
        self.a_flip = A("&Flip", ed.flip_selected, "Ctrl+Shift+T", "Mirror the selection", glyph_icon("⇋"))
        self.a_text = A("Add &Text", lambda: ed.add_annotation("Text"), None, "Add a text annotation")
        self.a_straighten = A("Straighten Connection", ed.straighten)

        self.a_zoom_in = A("Zoom &In", lambda: ed.view.zoom_by(1.25), [K.ZoomIn, "Ctrl+="])
        self.a_zoom_out = A("Zoom &Out", lambda: ed.view.zoom_by(0.8), K.ZoomOut)
        self.a_fit = A("&Fit to Window", ed.view.fit, "Ctrl+0", "Show the whole diagram", glyph_icon("⤢"))
        self.a_zoom_100 = A("Actual Size", lambda: ed.view.set_zoom(1.0), "Ctrl+1")

        self.a_check = A("&Check Model", self.check_model, "Ctrl+K", "Compile the model and report problems",
                         glyph_icon("✓", "#1e8449", bold=True))
        self.a_equations = A("Show &Equations…", self.show_equations, "Ctrl+E", "Show the model equations",
                             glyph_icon("Σ"))
        self.a_params = A("&Parameters…", self.show_parameters, "Ctrl+P", "All parameters of the model")
        self.a_globals = A("&Global Parameters…", self.edit_globals, None)
        self.a_sim = A("Start &Simulator", self.start_simulator, "Ctrl+R", "Open the simulator and run",
                       glyph_icon("▶", "#1e8449"))
        self.a_implode = A("&Implode", ed.implode_selected, "Ctrl+I", "Put the selection in a new submodel")
        self.a_explode = A("E&xplode", ed.explode_selected, "Ctrl+Shift+I", "Dissolve the selected submodel")
        self.a_enter = A("Go &Into Submodel", lambda: ed.enter_submodel(), "Ctrl+Down")
        self.a_up = A("Go &Up", ed.go_up, "Ctrl+Up", "Back to the parent diagram",
                      st.standardIcon(QStyle.SP_ArrowUp))

        self.a_lin = A("&Linearization…", self.linearization)
        self.a_ctrl = A("&Control Design…", self.control_design)
        self.a_sz = A("s↔z &Converter…", self.sz_converter)
        self.a_anim = A("&Animation…", self.animation)
        self.a_code = A("Export C/C++ &Code…", self.code_export)

        self.a_guide = A("&Quick Guide", self.quick_guide, K.HelpContents)
        self.a_update = A("Check for &Updates…", self.check_updates)
        self.a_update.setMenuRole(QAction.ApplicationSpecificRole)
        self.a_about = A("&About Bondsim", self.about)
        self.a_about.setMenuRole(QAction.AboutRole)

    def _make_menus(self):
        mb = self.menuBar()
        f = mb.addMenu("&File")
        f.addActions([self.a_new, self.a_open])
        self.recent_menu = f.addMenu("Open &Recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        self.example_menu = f.addMenu("Open E&xample")
        self.example_menu.aboutToShow.connect(self._fill_examples)
        f.addAction(self.a_import)
        f.addAction(self.a_export_emx)
        f.addSeparator()
        f.addActions([self.a_save, self.a_save_as])
        f.addSeparator()
        f.addAction(self.a_export_img)
        f.addSeparator()
        f.addAction(self.a_quit)

        e = mb.addMenu("&Edit")
        e.addActions([self.a_undo, self.a_redo])
        e.addSeparator()
        e.addActions([self.a_cut, self.a_copy, self.a_paste, self.a_dup, self.a_delete])
        e.addSeparator()
        e.addAction(self.a_select_all)
        e.addSeparator()
        e.addActions([self.a_rotate, self.a_flip, self.a_straighten, self.a_text])

        v = mb.addMenu("&View")
        v.addActions([self.a_zoom_in, self.a_zoom_out, self.a_zoom_100, self.a_fit])
        v.addSeparator()
        for d in (self.lib_dock, self.prop_dock, self.msg_dock):
            v.addAction(d.toggleViewAction())

        m = mb.addMenu("&Model")
        m.addActions([self.a_check, self.a_equations, self.a_params, self.a_globals])
        m.addSeparator()
        m.addAction(self.a_sim)
        m.addSeparator()
        m.addActions([self.a_implode, self.a_explode, self.a_enter, self.a_up])

        t = mb.addMenu("&Tools")
        t.addActions([self.a_lin, self.a_ctrl, self.a_sz])
        t.addSeparator()
        t.addActions([self.a_anim, self.a_code])

        h = mb.addMenu("&Help")
        h.addActions([self.a_guide, self.a_update, self.a_about])

    def _make_toolbar(self):
        tb = QToolBar("Main")
        tb.setObjectName("maintoolbar")
        tb.setIconSize(QSize(20, 20))
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        tb.setMovable(False)
        self.addToolBar(tb)
        for a in (self.a_new, self.a_open, self.a_save):
            tb.addAction(a)
        tb.addSeparator()
        for a in (self.a_undo, self.a_redo):
            tb.addAction(a)
        tb.addSeparator()
        for a in (self.a_rotate, self.a_flip, self.a_fit, self.a_up):
            tb.addAction(a)
        tb.addSeparator()
        for a in (self.a_check, self.a_equations, self.a_sim):
            tb.addAction(a)
        self.toolbar = tb

    # ------------------------------------------------------------------ state
    def _update_title(self):
        name = self.session.title.rstrip(" *") or "Untitled"
        self.setWindowTitle(f"{name}[*] — Bondsim")
        self.setWindowModified(self.session.dirty)
        if self.session.path:
            self.setWindowFilePath(self.session.path)

    def _update_actions(self):
        ed = self.editor
        self.a_undo.setEnabled(ed.can_undo())
        self.a_redo.setEnabled(ed.can_redo())
        self.a_up.setEnabled(bool(ed.path))
        comps = ed.selected_components()
        has = bool(ed.selected_items())
        for a in (self.a_cut, self.a_copy, self.a_dup, self.a_rotate, self.a_flip, self.a_implode):
            a.setEnabled(bool(comps))
        self.a_delete.setEnabled(has)
        subs = [c for c in comps if c.is_submodel]
        self.a_explode.setEnabled(bool(subs))
        self.a_enter.setEnabled(bool(subs))
        names = ed.path_names()
        self.path_label.setText(" › ".join(["Main"] + names) + "   ")

    def _message(self, level, text):
        self.messages.add(level, text)
        if level == "error":
            self.msg_dock.show()
            self.msg_dock.raise_()
        self.statusBar().showMessage(text.splitlines()[0] if text else "", 8000)

    # ------------------------------------------------------------------ files
    def ask_save(self) -> str:
        """'save' | 'discard' | 'cancel' (overridable in tests)."""
        r = QMessageBox.question(self, "Unsaved changes",
                                 f"Save the changes to {self.session.title.rstrip(' *')}?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                                 QMessageBox.Save)
        return {QMessageBox.Save: "save", QMessageBox.Discard: "discard"}.get(r, "cancel")

    def maybe_save(self) -> bool:
        if not self.session.dirty:
            return True
        ans = self.ask_save()
        if ans == "save":
            return self.save()
        return ans == "discard"

    def new_file(self):
        if not self.maybe_save():
            return
        self.session.new()
        self.editor.clear_undo()
        self.messages.clear()

    def open_dialog(self):
        if not self.maybe_save():
            return
        start = os.path.dirname(self.session.path) if self.session.path else str(Path.home())
        fn, _ = QFileDialog.getOpenFileName(
            self, "Open Model", start,
            "Models (*.bsim *.emx *.emz);;Bondsim models (*.bsim);;20-sim models (*.emx *.emz);;All files (*)")
        if fn:
            self.open_file(fn, ask=False)

    def import_dialog(self):
        if not self.maybe_save():
            return
        start = os.path.dirname(self.session.path) if self.session.path else str(Path.home())
        fn, _ = QFileDialog.getOpenFileName(self, "Import 20-sim Model", start, "20-sim models (*.emx *.emz)")
        if fn:
            self.import_20sim(fn)

    def open_file(self, path: str, ask=True) -> bool:
        if ask and not self.maybe_save():
            return False
        if os.path.splitext(path)[1].lower() in (".emx", ".emz"):
            return self.import_20sim(path)
        try:
            self.session.open(path)
        except Exception as err:
            QMessageBox.warning(self, "Open Model", f"Could not open {path}:\n{err}")
            self.session.message.emit("error", f"Could not open {path}: {err}")
            return False
        self.editor.clear_undo()
        self.messages.clear()
        self._add_recent(path)
        self.session.message.emit("info", f"Opened {path}")
        QTimer.singleShot(0, self.editor.view.fit)
        return True

    def import_20sim(self, path: str) -> bool:
        """Open a 20-sim model (.emx/.emz) as a new, unsaved Bondsim model."""
        try:
            from ..core.emx import import_emx
            proj, rep = import_emx(path)
        except Exception as err:
            QMessageBox.warning(self, "Import 20-sim Model", f"Could not import {path}:\n{err}")
            self.session.message.emit("error", f"Could not import {path}: {err}")
            return False
        proj.path = None
        self.session.replace_project(proj)
        self.session.dirty = True
        self.editor.clear_undo()
        self.messages.clear()
        self._update_title()
        counts = ", ".join(f"{v} {k}" for k, v in sorted(getattr(rep, "counts", {}).items()))
        self.session.message.emit("info", f"Imported 20-sim model {os.path.basename(path)}"
                                          + (f" ({counts})" if counts else "") + ". Save it as a .bsim file.")
        for w in getattr(rep, "warnings", []):
            self.session.message.emit("warning", str(w))
        QTimer.singleShot(0, self.editor.view.fit)
        return True

    def export_20sim(self, path: str | None = None) -> bool:
        """Save the model as a 20-sim model (.emx)."""
        if path is None:
            base = os.path.splitext(self.session.path)[0] if self.session.path else str(Path.home() / "model")
            path, _ = QFileDialog.getSaveFileName(self, "Export as 20-sim Model", base + ".emx",
                                                  "20-sim models (*.emx)")
            if not path:
                return False
        if not path.lower().endswith(".emx"):
            path += ".emx"
        try:
            from ..core.emx_export import export_emx
            _, rep = export_emx(self.session.project, path)
        except Exception as err:
            QMessageBox.warning(self, "Export as 20-sim Model", f"Could not export:\n{err}")
            return False
        self.session.message.emit("info", f"Exported 20-sim model {path}")
        for w in rep.warnings:
            self.session.message.emit("warning", str(w))
        if rep.warnings:
            QMessageBox.information(
                self, "Export as 20-sim Model",
                f"Saved {os.path.basename(path)}.\n\nSome parts could not be exported exactly:\n\n• "
                + "\n• ".join(rep.warnings[:12]) + ("\n…" if len(rep.warnings) > 12 else ""))
        else:
            self.statusBar().showMessage(f"Exported {path}", 5000)
        return True

    def save(self) -> bool:
        if not self.session.path:
            return self.save_as()
        try:
            self.session.save()
        except Exception as err:
            QMessageBox.warning(self, "Save", f"Could not save:\n{err}")
            return False
        self._add_recent(self.session.path)
        self.statusBar().showMessage(f"Saved {self.session.path}", 5000)
        return True

    def save_as(self, path: str | None = None) -> bool:
        if path is None:
            start = self.session.path or str(Path.home() / "model.bsim")
            path, _ = QFileDialog.getSaveFileName(self, "Save Model As", start, "Bondsim models (*.bsim)")
            if not path:
                return False
        if not path.lower().endswith(".bsim"):
            path += ".bsim"
        try:
            self.session.save(path)
        except Exception as err:
            QMessageBox.warning(self, "Save", f"Could not save:\n{err}")
            return False
        self._add_recent(path)
        self._update_title()
        self.statusBar().showMessage(f"Saved {path}", 5000)
        return True

    def export_image(self, path: str | None = None):
        if path is None:
            base = os.path.splitext(self.session.path)[0] if self.session.path else str(Path.home() / "diagram")
            name = self.editor.path_names()
            if name:
                base += "_" + "_".join(name)
            path, flt = QFileDialog.getSaveFileName(self, "Export Diagram Image", base + ".png",
                                                    "PNG image (*.png);;SVG image (*.svg);;PDF document (*.pdf)")
            if not path:
                return
            if not os.path.splitext(path)[1]:
                path += {"SVG": ".svg", "PDF": ".pdf"}.get(flt[:3], ".png")
        try:
            self.editor.export_image(path)
        except Exception as err:
            QMessageBox.warning(self, "Export", f"Could not export the image:\n{err}")

    def recent_files(self) -> list[str]:
        v = self.settings.value("recent", [])
        if isinstance(v, str):
            v = [v]
        return [p for p in (v or []) if isinstance(p, str)]

    def _add_recent(self, path):
        path = os.path.abspath(path)
        lst = [p for p in self.recent_files() if p != path]
        lst.insert(0, path)
        self.settings.setValue("recent", lst[:MAX_RECENT])

    def _fill_recent(self):
        m = self.recent_menu
        m.clear()
        files = [p for p in self.recent_files() if os.path.exists(p)]
        if not files:
            a = m.addAction("(no recent files)")
            a.setEnabled(False)
            return
        for p in files:
            m.addAction(os.path.basename(p), lambda p=p: self.open_file(p)).setToolTip(p)
        m.addSeparator()
        m.addAction("Clear Menu", lambda: self.settings.setValue("recent", []))

    def example_files(self) -> list[Path]:
        return sorted(EXAMPLES.glob("*.bsim")) if EXAMPLES.is_dir() else []

    def _fill_examples(self):
        m = self.example_menu
        m.clear()
        files = self.example_files()
        if not files:
            a = m.addAction("(no examples found)")
            a.setEnabled(False)
            return
        for p in files:
            title = p.stem.replace("_", " ")
            m.addAction(title, lambda p=p: self.open_file(str(p)))

    def closeEvent(self, event):
        if getattr(self, "force_close", False) or self.maybe_save():
            for w in list(self._windows) + ([self._sim] if self._sim is not None else []):
                try:
                    w.close()
                except RuntimeError:
                    pass
            self.settings.setValue("geometry", self.saveGeometry())
            self.settings.setValue("windowState", self.saveState())
            event.accept()
        else:
            event.ignore()

    # ------------------------------------------------------------------ model
    def check_model(self) -> bool:
        try:
            cm = self.session.compile()
        except Exception as err:
            if type(err).__name__ != "CompileError":
                self.session.message.emit("error", f"{type(err).__name__}: {err}")
            return False
        n_in = len(getattr(cm, "source_names", []))
        extra = f", {len(cm.demoted)} dependent storage(s) eliminated" if getattr(cm, "demoted", None) else ""
        self.session.message.emit("info", f"Model OK: {len(cm.state_names)} states, {n_in} inputs, "
                                          f"{len(cm.param_keys)} parameters{extra}.")
        return True

    def show_equations(self):
        from .dialogs import EquationsDialog
        try:
            cm = self.session.compile()
        except Exception as err:
            if type(err).__name__ != "CompileError":
                self.session.message.emit("error", str(err))
            return
        dlg = EquationsDialog(cm, self)
        dlg.show()
        self._windows.append(dlg)

    def show_parameters(self):
        from .dialogs import ParametersDialog
        dlg = ParametersDialog(self.session, None, self)      # session.set_parameter makes the undo step
        dlg.show()
        self._windows.append(dlg)

    def edit_globals(self):
        from .dialogs import GlobalsDialog
        dlg = GlobalsDialog(self.session.project.globals, self)
        if dlg.exec():
            vals = dlg.values()
            if vals != self.session.project.globals:
                self.editor.push_undo()
                self.session.project.globals = vals
                self.session.mark_changed()

    def start_simulator(self):
        try:
            from .simwindow import SimulatorWindow
        except ImportError as err:
            self._unavailable("Simulator", err)
            return None
        if not self.check_model():
            return None
        if self._sim is None:
            self._sim = SimulatorWindow(self.session, None)
        self._sim.show()
        self._sim.raise_()
        self._sim.activateWindow()
        run = getattr(self._sim, "run", None)
        if callable(run):
            run()
        return self._sim

    def _unavailable(self, what, err=None):
        msg = f"{what} is not available yet in this installation."
        if err is not None:
            msg += f" ({err})"
        self.session.message.emit("warning", msg)
        QMessageBox.information(self, what, msg)

    def _open_tool(self, module, cls, *args, **kw):
        try:
            mod = __import__(f"bondsim.gui.{module}", fromlist=[cls])
            klass = getattr(mod, cls)
        except (ImportError, AttributeError) as err:
            self._unavailable(cls.replace("Dialog", "").replace("Window", ""), err)
            return None
        try:
            w = klass(self.session, self, *args, **kw)
        except Exception as err:
            self.session.message.emit("error", f"{cls}: {err}")
            return None
        w.show()
        w.raise_()
        self._windows.append(w)
        return w

    def linearization(self):
        return self._open_tool("linwindow", "LinearizationDialog")

    def control_design(self):
        return self._open_tool("linwindow", "ControlDesignDialog")

    def animation(self):
        return self._open_tool("animation", "AnimationWindow")

    def code_export(self):
        path = None
        subs = [c for c in self.editor.selected_components() if c.is_submodel]
        if subs:
            path = self.editor.path_prefix() + subs[0].name
        elif self.editor.path:
            path = self.editor.path_prefix().rstrip(".")
        return self._open_tool("codeexport", "CodeExportDialog", path=path)

    def sz_converter(self):
        try:
            from .linwindow import DiscretizeDialog
        except ImportError as err:
            self._unavailable("The s↔z converter", err)
            return
        num, den = "[1]", "[1 1]"
        tfs = [c for c in self.editor.selected_components() if c.type == "TransferFunction"]
        if tfs:
            num = tfs[0].params.get("numerator", num)
            den = tfs[0].params.get("denominator", den)
        dlg = DiscretizeDialog(self, num=num, den=den)
        if dlg.exec():
            r = dlg.result()
            if isinstance(r, dict):
                self.session.message.emit("info", f"Discrete transfer function ({r.get('method', '')}, "
                                                  f"Ts = {r.get('ts')}): numerator {r.get('num')}, "
                                                  f"denominator {r.get('den')}")
                if tfs and QMessageBox.question(
                        self, "s↔z Converter",
                        f"Replace {tfs[0].name} by this discrete transfer function?") == QMessageBox.Yes:
                    self.editor.discretize_block(tfs[0], r)

    # ------------------------------------------------------------------ help
    def quick_guide(self):
        from .dialogs import QuickGuideDialog
        dlg = QuickGuideDialog(self)
        dlg.show()
        self._windows.append(dlg)

    def check_updates(self):
        from .updatewin import UpdateDialog
        UpdateDialog(self).show()

    def about(self):
        QMessageBox.about(self, "About Bondsim",
                          f"<h3>Bondsim {__version__}</h3><p>Modelling and simulation with bond graphs, iconic diagrams "
                          "and block diagrams.</p>"
                          "<p>Python · PySide6 · NumPy · SciPy · SymPy</p>"
                          "<p><a href='https://github.com/krlberg/bondsim'>github.com/krlberg/bondsim</a></p>")
