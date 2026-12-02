"""Time simulation of a compiled model (continuous + sampled discrete parts)."""
from __future__ import annotations

import time as _time
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from .compiler import CompiledModel, CompileError, _deps_closure

METHODS = {
    "euler": "Euler (fixed step)",
    "rk4": "Runge-Kutta 4 (fixed step)",
    "rk23": "Runge-Kutta 2/3 (adaptive)",
    "rk45": "Runge-Kutta-Dormand-Prince 4/5 (adaptive)",
    "dop853": "Dormand-Prince 8 (adaptive, high accuracy)",
    "bdf": "BDF (adaptive, stiff)",
    "radau": "Radau IIA (adaptive, stiff)",
    "lsoda": "LSODA (adaptive, auto stiff)",
}
_SCIPY = {"rk23": "RK23", "rk45": "RK45", "dop853": "DOP853", "bdf": "BDF", "radau": "Radau", "lsoda": "LSODA"}


class SimulationCancelled(Exception):
    pass


@dataclass
class SimResult:
    t: np.ndarray
    data: dict
    names: list
    label: str = ""
    settings: dict = field(default_factory=dict)
    overrides: dict = field(default_factory=dict)
    elapsed: float = 0.0
    state_names: list = field(default_factory=list)

    def __getitem__(self, name):
        if name in ("time", "t"):
            return self.t
        return self.data[name]

    def __contains__(self, name):
        return name in self.data or name in ("time", "t")

    def at(self, name, t):
        return float(np.interp(t, self.t, self[name]))

    def to_csv(self, path, names=None):
        names = names or self.names
        cols = [self.t] + [self.data[n] for n in names]
        header = ",".join(["time"] + names)
        np.savetxt(path, np.column_stack(cols), delimiter=",", header=header, comments="")


def _has_feedthrough(b) -> bool:
    """True when the block output depends directly on its input (D != 0)."""
    return bool(b.D.size) and bool(np.any(b.D != 0))


def _dblock_order(cm: CompiledModel, feedthrough_only: bool = False):
    """Topological order of discrete blocks (a block after the blocks it reads).

    With ``feedthrough_only`` only reads of blocks with direct feedthrough count;
    the outputs of the other blocks (y = C x) are known before any input is read."""
    k = 0
    owner = {}
    for bi, b in enumerate(cm.dblocks):
        if feedthrough_only and not _has_feedthrough(b):
            continue
        for s in b.outs:
            owner[s] = bi
            k += 1
    deps = []
    for bi, b in enumerate(cm.dblocks):
        need = _deps_closure(cm._assign_idx, cm.assignments, b.inputs)
        syms = set()
        for e in b.inputs:
            syms |= sp.sympify(e).free_symbols
        for i in need:
            syms |= cm.assignments[i][1].free_symbols
        deps.append({owner[s] for s in syms if s in owner and owner[s] != bi})
    order, done, temp = [], set(), set()

    def visit(i):
        if i in done:
            return
        if i in temp:
            return  # loop through discrete blocks: keep the given order
        temp.add(i)
        for j in sorted(deps[i]):
            visit(j)
        temp.discard(i)
        done.add(i)
        order.append(i)
    for i in range(len(cm.dblocks)):
        visit(i)
    return order


def simulate(cm: CompiledModel, settings: dict | None = None, overrides: dict | None = None,
             progress=None, cancel=None, label: str = "") -> SimResult:
    cm = cm.for_overrides(overrides)   # recompiles if a built-in parameter is overridden
    now = [float((settings or {}).get("t_start", cm.settings.get("t_start", 0.0)))]
    try:
        return _simulate(cm, settings, overrides, progress, cancel, label, now)
    except (ValueError, ArithmeticError) as err:
        # math.sqrt/log of a negative number, overflow, ... inside the model equations
        raise CompileError(f"math error at t = {now[0]:g} s: {err} "
                           "(square root or logarithm of a negative number, division by zero?)") from None


def _simulate(cm, settings, overrides, progress, cancel, label, now) -> SimResult:
    s = dict(cm.settings)
    s.update(settings or {})
    t0, t1 = float(s["t_start"]), float(s["t_end"])
    if t1 <= t0:
        raise CompileError("the end time must be after the start time")
    method = str(s.get("method", "rk45")).lower()
    if method not in METHODS:
        raise CompileError(f"unknown integration method '{method}'")
    p = cm.param_vector(overrides)
    npts = max(2, int(s.get("output_points", 2001)))
    t_out = np.linspace(t0, t1, npts)
    started = _time.perf_counter()

    # discrete bookkeeping
    nd = sum(len(b.outs) for b in cm.dblocks)
    d = np.zeros(nd)
    xd = [b.x0.copy() for b in cm.dblocks]
    out_slices = []
    in_slices = []
    k = ki = 0
    for b in cm.dblocks:
        out_slices.append(slice(k, k + len(b.outs)))
        in_slices.append(slice(ki, ki + len(b.inputs)))
        k += len(b.outs)
        ki += len(b.inputs)
    order = _dblock_order(cm, feedthrough_only=True) if cm.dblocks else []
    feedthrough = [_has_feedthrough(b) for b in cm.dblocks]
    gts = float(s.get("discrete_ts", 0.0005))
    if cm.dblocks and gts <= 0:
        raise CompileError("the discrete sample time must be positive")
    ts_of = [b.ts if b.ts is not None else gts for b in cm.dblocks]
    n_samples = [0 for _ in cm.dblocks]
    next_sample = [t0 for _ in cm.dblocks]
    tol = 1e-9 * max(1.0, abs(t1 - t0))
    # jumps of step/pulse inputs: integrate up to them exactly (see CompiledModel brk)
    with np.errstate(all="ignore"):
        brk = np.asarray(cm.fn["brk"](t0, p), dtype=float) if "brk" in cm.fn else np.zeros(0)
    breaks = sorted({float(b) for b in brk if np.isfinite(b) and t0 + tol < b < t1 - tol})
    seg_hi = [t1]

    def values(t, x):
        now[0] = t
        u, du = cm.input_values(t, p)
        xdv, dl = cm.xdot(t, x, u, du, d, p, return_dl=True)
        return u, du, xdv, dl

    def do_samples(t, x):
        due = [i for i in order if abs(next_sample[i] - t) <= tol]
        # 1. outputs that only depend on the block state: y[k] = C x[k]
        for i in due:
            b = cm.dblocks[i]
            if not feedthrough[i]:
                d[out_slices[i]] = b.C @ xd[i] if b.C.size else 0.0
        # 2. read the inputs u[k] (after the outputs they depend on) and set y[k] = C x + D u
        inputs = {}
        for i in due:
            b = cm.dblocks[i]
            u, du, _xdv, dl = values(t, x)
            inp = np.asarray(cm.fn["dinp"](t, x, dl, u, du, d, p), dtype=float)[in_slices[i]]
            inputs[i] = inp
            if feedthrough[i]:
                d[out_slices[i]] = (b.C @ xd[i] if b.C.size else 0.0) + b.D @ inp
        # 3. state update x[k+1] = A x[k] + B u[k]
        for i in due:
            b = cm.dblocks[i]
            if b.A.size:
                xd[i] = b.A @ xd[i] + b.B @ inputs[i]
            n_samples[i] += 1
            next_sample[i] = t0 + n_samples[i] * ts_of[i]   # no drift from summing ts
        return bool(due)

    def f(t, x):
        # inside a segment the inputs are continuous: at its end use the value just before
        # (a step at the end of the segment belongs to the next one)
        if t >= seg_hi[0]:
            t = np.nextafter(seg_hi[0], -np.inf)
        now[0] = t
        u, du = cm.input_values(t, p)
        return cm.xdot(t, x, u, du, d, p)

    x = cm.initial_state(p, t0)
    nobs = len(cm.obs_names)
    rec = np.full((npts, nobs), np.nan)
    rec_i = 0

    def checked_obs(t, xv):
        """All observed values at (t, x); a clear error when some are inf or NaN."""
        with np.errstate(all="ignore"):
            u, du, _xdv, dl = values(t, xv)
            row = np.asarray(cm.observe_all(t, xv, dl, u, du, d, p), dtype=float)
        bad = ~np.isfinite(row)
        if bad.any():
            names = [cm.obs_names[i] for i in np.flatnonzero(bad)]
            raise CompileError(f"{', '.join(names[:4])}{' …' if len(names) > 4 else ''} "
                               f"{'is' if len(names) == 1 else 'are'} not a finite number at t = {t:g} s "
                               "(division by zero, log/sqrt of a negative value, or NaN in data?)")
        return row

    def record(t, xv):
        nonlocal rec_i
        rec[rec_i] = checked_obs(t, xv)
        rec_i += 1

    def check_cancel(t):
        if cancel is not None and cancel():
            raise SimulationCancelled()
        if progress is not None:
            progress((t - t0) / (t1 - t0))

    if cm.dblocks:
        do_samples(t0, x)
    record(t0, x)
    t = t0
    fixed = method in ("euler", "rk4")
    h = float(s.get("step", 1e-3))
    if fixed and h <= 0:
        raise CompileError("step size must be positive")
    last_report = _time.perf_counter()
    n_states = len(x)

    if cancel is not None and cancel():
        raise SimulationCancelled()
    while t < t1 - tol:
        if cancel is not None and cancel():
            raise SimulationCancelled()
        seg_end = min([t1] + [ns for ns in next_sample if ns > t + tol] + [b for b in breaks if b > t + tol])
        seg_hi[0] = seg_end
        inner = (t_out > t + tol) & (t_out < seg_end - tol)     # recorded during the segment
        if n_states == 0:
            for tj in t_out[inner]:
                record(tj, x)
            t = seg_end
        elif fixed:
            targets = list(t_out[inner])
            ti = 0
            while t < seg_end - tol:
                nxt = targets[ti] if ti < len(targets) else seg_end
                step = min(h, nxt - t)
                if method == "euler":
                    x = x + step * f(t, x)
                else:
                    k1 = f(t, x)
                    k2 = f(t + step / 2, x + step / 2 * k1)
                    k3 = f(t + step / 2, x + step / 2 * k2)
                    k4 = f(t + step, x + step * k3)
                    x = x + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                t = nxt if abs(t + step - nxt) <= tol else t + step
                if not np.all(np.isfinite(x)):
                    raise CompileError(f"simulation diverged at t = {t:g} s (try a smaller step)")
                if ti < len(targets) and abs(t - targets[ti]) <= tol:
                    record(t, x)
                    ti += 1
                if _time.perf_counter() - last_report > 0.1:
                    check_cancel(t)
                    last_report = _time.perf_counter()
            t = seg_end
        else:
            te = t_out[inner]
            sol = solve_ivp(f, (t, seg_end), x, method=_SCIPY[method], dense_output=len(te) > 0,
                            rtol=float(s.get("rtol", 1e-6)), atol=float(s.get("atol", 1e-8)),
                            max_step=float(s.get("max_step", np.inf)) or np.inf)
            if not sol.success:
                if len(sol.t):
                    checked_obs(sol.t[-1], sol.y[:, -1])     # explains inf/NaN failures
                raise CompileError(f"integration failed at t = {sol.t[-1] if len(sol.t) else t:g} s: {sol.message}")
            if len(te):
                ys = sol.sol(te)
                for j, tj in enumerate(te):
                    record(tj, ys[:, j])
            x = sol.y[:, -1]
            if not np.all(np.isfinite(x)):
                raise CompileError(f"simulation diverged near t = {seg_end:g} s")
            t = seg_end
            if _time.perf_counter() - last_report > 0.1:
                check_cancel(t)
                last_report = _time.perf_counter()
        if cm.dblocks:
            do_samples(t, x)          # discrete outputs change at the sample instant ...
        for tj in t_out[np.abs(t_out - t) <= tol]:
            if tj > t0 + tol:
                record(tj, x)         # ... and the stored point shows the new value
    rec = rec[:rec_i]
    tt = t_out[:rec_i]
    data = {n: rec[:, i] for i, n in enumerate(cm.obs_names)}
    if progress is not None:
        progress(1.0)
    return SimResult(tt, data, list(cm.obs_names), label, s, dict(overrides or {}),
                     _time.perf_counter() - started, list(cm.state_names))

