"""Shared application state for all windows.

One :class:`Session` exists per open model.  Windows never keep their own copy
of the project: they read ``session.project`` and call ``session.mark_changed()``
after editing it.  Compilation is cached until the next change.
"""
from __future__ import annotations

import copy
import json
import os

from PySide6.QtCore import QObject, Signal

from ..core import model as mdl
from ..core.compiler import CompileError, CompiledModel, compile_project
from ..core.simulator import SimResult


class Session(QObject):
    projectChanged = Signal()       # any edit of the model (structure, parameters, settings)
    projectReplaced = Signal()      # new / open / revert: everything must refresh
    resultsChanged = Signal()       # simulation results added or cleared
    compiled = Signal(object)       # CompiledModel after a successful compile
    message = Signal(str, str)      # level ('info' | 'warning' | 'error'), text
    selectPath = Signal(str)        # ask the editor to show/select a component by dotted path
    aboutToEdit = Signal()          # the project is about to be edited outside the diagram editor
    dirtyChanged = Signal()         # unsaved view settings (plots, animation): update the title

    MAX_RUNS = 12

    def __init__(self, project: mdl.Project | None = None):
        super().__init__()
        self.project = project or mdl.Project()
        self.dirty = False
        self._cm: CompiledModel | None = None
        self.results: list[SimResult] = []      # newest last
        self.measured: list[dict] = []          # [{"name", "t", "y", "file"}] imported data for plots

    # ---------------------------------------------------------------- project
    @property
    def path(self) -> str | None:
        return self.project.path

    @property
    def title(self) -> str:
        name = os.path.basename(self.project.path) if self.project.path else "Untitled"
        return name + (" *" if self.dirty else "")

    def mark_changed(self):
        self._cm = None
        self.dirty = True
        self.projectChanged.emit()

    def mark_dirty(self):
        """Unsaved change that needs no recompile (plot or animation setup)."""
        self.dirty = True
        self.dirtyChanged.emit()

    def begin_edit(self):
        """Call before editing the project outside the diagram editor (simulator, linearization,
        ...): the editor takes an undo snapshot, so a later undo does not silently revert it."""
        self.aboutToEdit.emit()

    def replace_project(self, project: mdl.Project):
        self.project = project
        self._cm = None
        self.dirty = False
        self.results.clear()
        self.projectReplaced.emit()
        self.resultsChanged.emit()

    def new(self):
        self.replace_project(mdl.Project())

    def open(self, path: str):
        self.replace_project(mdl.Project.load(path))

    def save(self, path: str | None = None):
        self.project.save(path)
        self.dirty = False
        self.projectChanged.emit()

    def snapshot(self) -> str:
        """Serialized project for undo/redo."""
        return json.dumps(self.project.to_json())

    def restore(self, snap: str):
        path = self.project.path
        view = self.project.plots, self.project.animation
        self.project = mdl.Project.from_json(json.loads(snap), path)
        # plot and animation setups are view settings, not model edits: undo keeps them
        self.project.plots, self.project.animation = view
        self._cm = None
        self.dirty = True
        self.projectReplaced.emit()

    # ---------------------------------------------------------------- settings
    def settings(self) -> dict:
        return mdl.settings_of(self.project)

    def set_settings(self, values: dict):
        s = dict(self.project.settings or {})
        s.update(values)
        if s != (self.project.settings or {}):
            self.begin_edit()
        self.project.settings = s
        self.mark_changed()

    # ---------------------------------------------------------------- compile
    def compile(self, overrides: dict | None = None) -> CompiledModel:
        """Compile (cached). Raises CompileError; also emits message('error')."""
        if overrides:
            return compile_project(self.project, overrides)
        if self._cm is None:
            try:
                self._cm = compile_project(self.project)
            except CompileError as err:
                self.message.emit("error", str(err))
                if err.path:
                    self.selectPath.emit(err.path)
                raise
            for w in self._cm.warnings:
                self.message.emit("warning", w)
            self.compiled.emit(self._cm)
        return self._cm

    @property
    def compiled_model(self) -> CompiledModel | None:
        return self._cm

    # ---------------------------------------------------------------- results
    def add_result(self, r: SimResult, keep_previous: bool = True):
        if not keep_previous:
            self.results.clear()
        if not r.label:
            r.label = f"run {len(self.results) + 1}"
        self.results.append(r)
        del self.results[:-self.MAX_RUNS]
        self.resultsChanged.emit()

    def clear_results(self, keep_last: bool = False):
        self.results[:] = self.results[-1:] if keep_last and self.results else []
        self.resultsChanged.emit()

    @property
    def last_result(self) -> SimResult | None:
        return self.results[-1] if self.results else None

    def add_measured(self, name: str, t, y, file: str = ""):
        self.measured.append({"name": name, "t": t, "y": y, "file": file})
        self.resultsChanged.emit()

    # ---------------------------------------------------------------- helpers
    def parameter_list(self) -> list[dict]:
        """All real parameters of the compiled model: key, value text, unit, owner."""
        cm = self.compile()
        out = []
        vals = cm.param_values_default
        for k in cm.param_keys:
            e = cm.param_table.entries[k]
            out.append({"key": k, "text": e["text"], "value": vals[k], "unit": e["unit"],
                        "owner": e["owner"], "name": e["name"], "desc": e["desc"]})
        return out

    def set_parameter(self, key: str, text: str):
        """Change a parameter by its compiled key (e.g. 'Motor.R.R' or a global name)."""
        for g in self.project.globals:
            if g.get("name") == key:
                self.begin_edit()
                g["value"] = text
                self.mark_changed()
                return
        owner, _, name = key.rpartition(".")
        comp, _dg = mdl.find_path(self.project, owner)
        if comp is None:
            raise KeyError(key)
        self.begin_edit()
        code = comp.params.get("code")
        new_code = mdl.set_code_parameter(code, name, text) if isinstance(code, str) and name != "code" else None
        if new_code is not None:
            comp.params["code"] = new_code       # keep the equations the single source of the value
            comp.params.pop(name, None)
        else:
            comp.params[name] = text
        self.mark_changed()

    def deepcopy_project(self) -> mdl.Project:
        return copy.deepcopy(self.project)
