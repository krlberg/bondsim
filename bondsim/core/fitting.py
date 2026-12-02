"""Parameter sweeps and curve fitting against measured data."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .compiler import CompiledModel
from .simulator import _SCIPY, SimResult, SimulationCancelled, simulate


def sweep(cm: CompiledModel, settings: dict, key: str, values, base_overrides=None,
          progress=None, cancel=None) -> list[SimResult]:
    out = []
    values = list(values)
    for i, v in enumerate(values):
        ov = dict(base_overrides or {})
        ov[key] = float(v)
        r = simulate(cm, settings, ov, cancel=cancel, label=f"{key} = {float(v):g}")
        out.append(r)
        if progress:
            progress((i + 1) / len(values))
    return out


@dataclass
class FitResult:
    values: dict
    cost: float
    rms: float
    result: SimResult
    success: bool
    message: str
    nfev: int


def fit(cm: CompiledModel, settings: dict, params, target: str, t_meas, y_meas,
        base_overrides=None, progress=None, cancel=None, max_nfev=200, t_range=None) -> FitResult:
    """Least-squares fit of parameters so that variable ``target`` follows the data.

    params: list of (key, initial, lower, upper); bounds may be None.
    """
    t_meas = np.asarray(t_meas, float)
    y_meas = np.asarray(y_meas, float)
    ok = np.isfinite(t_meas) & np.isfinite(y_meas)       # empty CSV cells
    order = np.argsort(t_meas[ok], kind="stable")
    t_meas, y_meas = t_meas[ok][order], y_meas[ok][order]
    if t_range is not None:
        m = (t_meas >= t_range[0]) & (t_meas <= t_range[1])
        t_meas, y_meas = t_meas[m], y_meas[m]
    if len(t_meas) < 2:
        raise ValueError("not enough measured points in the selected time range")
    keys = [p[0] for p in params]
    x0 = np.array([float(p[1]) for p in params])
    lo = np.array([-np.inf if p[2] is None else float(p[2]) for p in params])
    hi = np.array([np.inf if p[3] is None else float(p[3]) for p in params])
    span = np.where(np.isfinite(hi - lo), hi - lo, np.maximum(1.0, np.abs(x0)))
    x0 = np.clip(x0, lo + 1e-9 * span, hi - 1e-9 * span)
    # scale: optimise relative changes so parameters of different size behave alike
    scale = np.where(np.abs(x0) > 0, np.abs(x0), 1.0)
    s = dict(settings)
    s["t_start"] = min(float(s.get("t_start", 0.0)), float(t_meas[0]))
    s["t_end"] = max(float(t_meas[-1]), s["t_start"] + 1e-9)
    s["output_points"] = max(int(s.get("output_points", 2001)), min(20001, 4 * len(t_meas)))
    if _SCIPY.get(str(s.get("method", "rk45")).lower()):
        # The Jacobian comes from finite differences of whole simulations: with the
        # default tolerances the adaptive step-size noise swamps the parameter effect
        # and the optimiser stops early (e.g. -20 % on a wheel friction) while
        # reporting success. Fixed-step methods are smooth in the parameters.
        s["rtol"] = min(float(s.get("rtol", 1e-6)), 1e-9)
        s["atol"] = min(float(s.get("atol", 1e-8)), 1e-12)
    count = [0]

    def run(xs):
        ov = dict(base_overrides or {})
        ov.update({k: float(v) for k, v in zip(keys, xs * scale)})
        return simulate(cm, s, ov, cancel=cancel)

    def residual(xs):
        count[0] += 1
        if progress:
            progress(min(0.99, count[0] / max_nfev))
        if cancel is not None and cancel():
            raise SimulationCancelled()
        try:
            r = run(xs)
        except SimulationCancelled:
            raise
        except Exception:
            return np.full(len(t_meas), 1e6)
        y = np.interp(t_meas, r.t, r[target])
        return y - y_meas

    res = least_squares(residual, x0 / scale, bounds=(lo / scale, hi / scale), max_nfev=max_nfev,
                        x_scale="jac", diff_step=1e-4)
    best = res.x * scale
    final = run(res.x)
    final.label = "fit: " + ", ".join(f"{k}={v:.4g}" for k, v in zip(keys, best))
    rms = float(np.sqrt(np.mean(res.fun ** 2)))
    if progress:
        progress(1.0)
    return FitResult(dict(zip(keys, best)), float(res.cost), rms, final, bool(res.success),
                     str(res.message), int(res.nfev))
