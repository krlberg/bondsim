"""Matplotlib plot area of the simulator window.

A plot setup ("spec") is a plain dict so that it can be stored in ``project.plots``::

    {"title": "", "x": "time", "ys": ["Motor.omega", "meas:omega_measured"],
     "xlabel": "", "ylabel": "", "grid": True, "legend": True, "meas_style": "markers"}

``ys`` entries starting with ``meas:`` refer to imported measured data
(``session.measured``) by name.  :func:`draw_plots` renders a list of specs into
any matplotlib Figure (the on-screen canvas and figure export share it).
"""
from __future__ import annotations

import copy

import matplotlib
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

TIME = "time"
MEAS_PREFIX = "meas:"
VAR_MIME = "application/x-bondsim-variables"

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b",
           "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]
MEAS_COLORS = ["#222222", "#5a5a5a", "#8a2be2", "#006d5b"]
HINT = "Check variables in the browser on the left\n(or drag them onto this plot)"

DEFAULT_SPEC = {"title": "", "x": TIME, "ys": [], "xlabel": "", "ylabel": "",
                "grid": True, "legend": True, "meas_style": "markers"}


def default_spec(**kw) -> dict:
    s = copy.deepcopy(DEFAULT_SPEC)
    s.update(kw)
    return s


def normalize_spec(d) -> dict:
    """Fill in defaults and drop junk so a stored spec can always be drawn."""
    s = default_spec()
    if isinstance(d, dict):
        for k in DEFAULT_SPEC:
            if k in d:
                s[k] = copy.deepcopy(d[k])
    s["ys"] = [str(y) for y in (s["ys"] or []) if str(y)]
    s["x"] = str(s["x"] or TIME)
    for k in ("title", "xlabel", "ylabel"):
        s[k] = str(s[k] or "")
    s["grid"] = bool(s["grid"])
    s["legend"] = bool(s["legend"])
    if s["meas_style"] not in ("markers", "line"):
        s["meas_style"] = "markers"
    return s


def find_measured(measured, name):
    for m in reversed(measured or []):
        if m.get("name") == name:
            return m
    return None


def _series(result, name):
    if name in (TIME, "t"):
        return result.t
    try:
        return result[name] if name in result else None
    except KeyError:
        return None


def _shorten(text: str, n: int = 48) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def draw_plots(fig: Figure, specs, results, measured=(), selected: int | None = None,
               font_size: float = 9.0, line_scale: float = 1.0, hint: bool = True):
    """Clear ``fig`` and draw one stacked subplot per spec. Returns the axes list."""
    rc = {"font.size": font_size, "axes.titlesize": font_size * 1.1,
          "axes.labelsize": font_size, "legend.fontsize": font_size * 0.85,
          "xtick.labelsize": font_size * 0.9, "ytick.labelsize": font_size * 0.9,
          "axes.titleweight": "bold"}
    fig.clear()
    specs = [normalize_spec(s) for s in specs] or [default_spec()]
    axes = []
    with matplotlib.rc_context(rc):
        time_master = None
        n = len(specs)
        for i, spec in enumerate(specs):
            share = time_master if spec["x"] == TIME else None
            ax = fig.add_subplot(n, 1, i + 1, sharex=share)
            if spec["x"] == TIME and time_master is None:
                time_master = ax
            max_chars = int(fig.get_figheight() * 72 / n * 0.8 / (0.62 * font_size))
            _draw_one(ax, spec, list(results or []), measured or [], line_scale, hint, max(10, max_chars))
            if selected is not None and i == selected and n > 1:
                ax.set_facecolor("#f5f9ff")
                for sp in ax.spines.values():
                    sp.set_edgecolor("#3d7bd9")
                    sp.set_linewidth(1.3)
            axes.append(ax)
        time_axes = [ax for ax, s in zip(axes, specs) if s["x"] == TIME]
        # shared time axes: only the lowest one carries tick labels and label
        for ax in time_axes[:-1]:
            if axes.index(ax) + 1 < len(axes) and specs[axes.index(ax) + 1]["x"] == TIME:
                ax.tick_params(labelbottom=False)
                ax.set_xlabel("")
    return axes


def _draw_one(ax, spec, results, measured, line_scale=1.0, hint=True, max_chars=48):
    xname = spec["x"]
    model_ys = [y for y in spec["ys"] if not y.startswith(MEAS_PREFIX)]
    meas_ys = [y[len(MEAS_PREFIX):] for y in spec["ys"] if y.startswith(MEAS_PREFIX)]
    nr = len(results)
    per_run_colors = len(model_ys) == 1 and nr > 1
    count = 0
    for ri, r in enumerate(results):
        newest = ri == nr - 1
        x = _series(r, xname)
        if x is None:
            continue
        age = (ri + 1) / nr if nr > 1 else 1.0
        for vi, y in enumerate(model_ys):
            yv = _series(r, y)
            if yv is None:
                continue
            if per_run_colors:
                color = PALETTE[ri % len(PALETTE)]
                lw = 1.9 if newest else 1.3
                alpha = 1.0 if newest else 0.8
            else:
                color = PALETTE[vi % len(PALETTE)]
                lw = 1.9 if newest else 1.0
                alpha = 1.0 if newest else 0.2 + 0.45 * age
            label = y if nr == 1 else f"{y} ({r.label})"
            ax.plot(x, yv, color=color, lw=lw * line_scale, alpha=alpha, label=label,
                    zorder=3 if newest else 2)
            count += 1
    for mi, name in enumerate(meas_ys):
        m = find_measured(measured, name)
        if m is None:
            continue
        if xname == TIME:
            mx = np.asarray(m["t"], float)
        else:
            continue        # measured data has no model variable to plot against
        my = np.asarray(m["y"], float)
        color = MEAS_COLORS[mi % len(MEAS_COLORS)]
        if spec["meas_style"] == "line":
            ax.plot(mx, my, color=color, lw=0.9 * line_scale, alpha=0.85,
                    label=f"{name} (measured)", zorder=4)
        else:
            every = max(1, len(mx) // 300)
            ax.plot(mx, my, ls="none", marker="o", ms=2.8 * line_scale, mfc="none", mec=color,
                    mew=0.8, alpha=0.85, markevery=every, label=f"{name} (measured)", zorder=4)
        count += 1
    if spec["grid"]:
        ax.grid(True, color="#d0d0d0", lw=0.6)
    if spec["title"]:
        ax.set_title(spec["title"])
    ax.set_xlabel(spec["xlabel"] or ("time [s]" if xname == TIME else xname))
    names = model_ys or [f"{n} (measured)" for n in meas_ys]
    ax.set_ylabel(_shorten(spec["ylabel"] or ", ".join(names), max_chars))
    if count == 0:
        if hint:
            ax.text(0.5, 0.5, HINT if not spec["ys"] else "no data yet: press Run",
                    transform=ax.transAxes, ha="center", va="center", color="#8a8a8a",
                    fontsize=matplotlib.rcParams["font.size"])
    elif spec["legend"]:
        ncol = 2 if count > 8 else 1
        ax.legend(loc="best", ncol=ncol, framealpha=0.85)
    return count


def curve_values(ax, x):
    """[(label, value)] of all labelled lines of ``ax`` at abscissa ``x``."""
    out = []
    for ln in ax.get_lines():
        lab = ln.get_label()
        if lab.startswith("_"):
            continue
        xd = np.asarray(ln.get_xdata(), float)
        yd = np.asarray(ln.get_ydata(), float)
        if len(xd) == 0:
            continue
        if len(xd) > 1 and np.all(np.diff(xd) >= 0):
            if x < xd[0] or x > xd[-1]:
                continue
            v = float(np.interp(x, xd, yd))
        else:
            v = float(yd[int(np.nanargmin(np.abs(xd - x)))])
        out.append((lab, v))
    return out


class _Canvas(FigureCanvasQTAgg):
    """Figure canvas that accepts variables dragged from the variable browser."""

    def __init__(self, fig, area):
        super().__init__(fig)
        self._area = area
        self.setAcceptDrops(True)

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasFormat(VAR_MIME):
            ev.acceptProposedAction()
        else:
            super().dragEnterEvent(ev)

    def dragMoveEvent(self, ev):
        if ev.mimeData().hasFormat(VAR_MIME):
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        md = ev.mimeData()
        if not md.hasFormat(VAR_MIME):
            return
        names = [n for n in bytes(md.data(VAR_MIME)).decode().split("\n") if n]
        pos = ev.position()
        self._area.drop_names(names, pos.x(), pos.y())
        ev.acceptProposedAction()


class PlotArea(QWidget):
    """Stacked subplots with toolbar, selection, data cursor and drag & drop."""

    selectionChanged = Signal(int)
    specsChanged = Signal()
    propertiesRequested = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(8, 6), layout="constrained")
        self.canvas = _Canvas(self.figure, self)
        self.canvas.setFocusPolicy(Qt.ClickFocus)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setIconSize(self.toolbar.iconSize() * 0.85)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)
        self.specs: list[dict] = [default_spec()]
        self.selected = 0
        self.results = []
        self.measured = []
        self.axes = []
        self.cursor_enabled = True
        self.cursor_x: float | None = None
        self._cursor_artists = []
        self.canvas.mpl_connect("button_press_event", self._on_press)

    # ------------------------------------------------------------ specs
    def set_specs(self, specs):
        self.specs = [normalize_spec(s) for s in (specs or [])] or [default_spec()]
        self.selected = min(self.selected, len(self.specs) - 1)
        self.cursor_x = None
        self.redraw()
        self.selectionChanged.emit(self.selected)

    def current(self) -> dict:
        return self.specs[self.selected]

    def select(self, i: int):
        i = max(0, min(int(i), len(self.specs) - 1))
        if i != self.selected:
            self.selected = i
            self.redraw()
        self.selectionChanged.emit(i)

    def add_plot(self, spec=None):
        self.specs.append(normalize_spec(spec or default_spec()))
        self.selected = len(self.specs) - 1
        self._changed()
        self.selectionChanged.emit(self.selected)

    def remove_plot(self, i=None):
        i = self.selected if i is None else i
        if len(self.specs) <= 1:
            self.specs = [default_spec()]
        else:
            del self.specs[i]
        self.selected = min(self.selected, len(self.specs) - 1)
        self._changed()
        self.selectionChanged.emit(self.selected)

    def set_variables(self, i, ys):
        self.specs[i]["ys"] = list(dict.fromkeys(ys))
        self._changed()

    def toggle_variable(self, name, on, i=None):
        i = self.selected if i is None else i
        ys = list(self.specs[i]["ys"])
        if on and name not in ys:
            ys.append(name)
        elif not on and name in ys:
            ys.remove(name)
        self.set_variables(i, ys)

    def set_x(self, name, i=None):
        i = self.selected if i is None else i
        self.specs[i]["x"] = name or TIME
        self.cursor_x = None
        self._changed()

    def update_spec(self, i, values: dict):
        self.specs[i].update(values)
        self.specs[i] = normalize_spec(self.specs[i])
        self._changed()

    def _changed(self):
        self.redraw()
        self.specsChanged.emit()

    # ------------------------------------------------------------ data
    def set_data(self, results, measured):
        self.results = list(results or [])
        self.measured = list(measured or [])
        self.redraw()

    def redraw(self):
        self._cursor_artists = []
        self.axes = draw_plots(self.figure, self.specs, self.results, self.measured,
                               selected=self.selected, font_size=9.0)
        if self.cursor_x is not None:
            self._draw_cursor(self.cursor_x, self.selected)
        self.canvas.draw_idle()

    def line_count(self, i) -> int:
        """Number of labelled curves drawn in plot ``i`` (for tests and status)."""
        if i >= len(self.axes):
            return 0
        return sum(1 for ln in self.axes[i].get_lines() if not ln.get_label().startswith("_"))

    def line_labels(self, i) -> list[str]:
        return [ln.get_label() for ln in self.axes[i].get_lines() if not ln.get_label().startswith("_")]

    # ------------------------------------------------------------ interaction
    def axes_at(self, x_px, y_px):
        """Index of the subplot under widget position (logical pixels)."""
        if not self.axes:
            return self.selected
        r = self.canvas.device_pixel_ratio or 1.0
        fy = self.figure.bbox.height - y_px * r
        for i, ax in enumerate(self.axes):
            if ax.bbox.y0 <= fy <= ax.bbox.y1:
                return i
        # between plots: the one whose vertical centre is nearest
        dist = [abs(fy - 0.5 * (ax.bbox.y0 + ax.bbox.y1)) for ax in self.axes]
        return int(np.argmin(dist))

    def drop_names(self, names, x_px, y_px):
        i = self.axes_at(x_px, y_px)
        self.selected = i
        self.set_variables(i, list(self.specs[i]["ys"]) + list(names))
        self.selectionChanged.emit(i)

    def _on_press(self, ev):
        if ev.inaxes is None or ev.inaxes not in self.axes:
            return
        i = self.axes.index(ev.inaxes)
        if ev.dblclick:
            self.propertiesRequested.emit(i)
            return
        if i != self.selected:
            self.selected = i
            self.selectionChanged.emit(i)
            self.redraw()
        if self.toolbar.mode:     # zoom / pan active: leave the click to matplotlib
            return
        if ev.button == 1 and self.cursor_enabled and ev.xdata is not None:
            self.set_cursor(float(ev.xdata), i)
        elif ev.button == 3:
            self.set_cursor(None)

    def set_cursor(self, x, i=None):
        self.cursor_x = x
        for a in self._cursor_artists:
            try:
                a.remove()
            except (ValueError, NotImplementedError):
                pass
        self._cursor_artists = []
        if x is not None:
            self._draw_cursor(x, self.selected if i is None else i)
        self.canvas.draw_idle()

    def cursor_values(self, i=None):
        """{label: value} at the cursor for plot ``i`` (selected by default)."""
        i = self.selected if i is None else i
        if self.cursor_x is None or i >= len(self.axes):
            return {}
        return dict(curve_values(self.axes[i], self.cursor_x))

    def _draw_cursor(self, x, i):
        if i >= len(self.specs):
            return
        xname = self.specs[i]["x"]
        targets = [j for j, s in enumerate(self.specs) if s["x"] == xname] if xname == TIME else [i]
        for j in targets:
            ax = self.axes[j]
            self._cursor_artists.append(ax.axvline(x, color="#444444", lw=0.9, ls="--", zorder=5))
            vals = curve_values(ax, x)
            lines = [f"{'t' if xname == TIME else _shorten(xname, 20)} = {x:.5g}"]
            lines += [f"{_shorten(lab, 34)}: {v:.5g}" for lab, v in vals[:12]]
            if len(vals) > 12:
                lines.append(f"… {len(vals) - 12} more")
            txt = ax.text(0.01, 0.98, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
                          fontsize=8, family="monospace", zorder=6,
                          bbox=dict(boxstyle="round,pad=0.35", fc="#fffff4", ec="#999999", alpha=0.92))
            self._cursor_artists.append(txt)
