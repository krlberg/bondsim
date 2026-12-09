"""Run slow work (simulation, fitting, MATLAB) in a background thread.

Usage::

    def job(progress, cancelled):
        ...  # call progress(0..1); poll cancelled() and stop early if True
        return value

    w = run_in_thread(self, job, on_done=lambda v: ..., on_error=lambda msg: ...,
                      on_progress=lambda f: ...)
    w.cancel()   # request cancellation

Callbacks are invoked in the GUI thread.  Keep a reference to the returned
worker (it is also parented to ``owner``).
"""
from __future__ import annotations

import traceback

from PySide6.QtCore import QThread, Signal


class Worker(QThread):
    done = Signal(object)
    failed = Signal(str)
    progressed = Signal(float)

    def __init__(self, owner, fn):
        super().__init__(owner)
        self._fn = fn
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def cancelled(self) -> bool:
        return self._cancel

    def run(self):
        try:
            value = self._fn(self.progressed.emit, self.cancelled)
        except Exception as err:  # report everything to the GUI
            name = type(err).__name__
            if name == "SimulationCancelled":
                self.failed.emit("cancelled")
                return
            msg = str(err) or name
            if name not in ("CompileError", "ValueError", "ModelError", "SymbolicError", "UpdateError"):
                msg = f"{msg}\n\n{traceback.format_exc(limit=6)}"
            self.failed.emit(msg)
            return
        self.done.emit(value)


def run_in_thread(owner, fn, on_done=None, on_error=None, on_progress=None) -> Worker:
    w = Worker(owner, fn)
    if on_done:
        w.done.connect(on_done)
    if on_error:
        w.failed.connect(on_error)
    if on_progress:
        w.progressed.connect(on_progress)
    w.finished.connect(w.deleteLater)
    w.start()
    return w
