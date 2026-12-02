"""Linearisation and linear control design tools (replaces 20-sim's
Frequency Domain Toolbox / Model Linearization and the MATLAB steps)."""
from __future__ import annotations

from dataclasses import dataclass, field

import control as ct
import numpy as np
import scipy.linalg as sla

from .compiler import CompiledModel, CompileError


@dataclass
class LinearModel:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    states: list
    inputs: list
    outputs: list
    op_time: float = 0.0
    x_op: np.ndarray | None = None
    u_op: np.ndarray | None = None
    notes: list = field(default_factory=list)
    # derivative feedthrough of inputs that are differentiated inside the model:
    # xdot = A x + B u + B1 du/dt, y = C x + D u + D1 du/dt  (None: not present)
    B1: np.ndarray | None = None
    D1: np.ndarray | None = None

    def improper(self, out=0, inp=0) -> bool:
        """True when the out/inp transfer function has derivative (s) terms of the input."""
        return bool((self.B1 is not None and np.any(self.B1[:, inp]))
                    or (self.D1 is not None and np.any(self.D1[out, inp])))

    def ss(self):
        return ct.ss(self.A, self.B, self.C, self.D)

    def tf(self, out=0, inp=0, minimal=True, tol=1e-8):
        """Transfer function out/inp. Derivative feedthrough of the input (B1, D1) is
        included, so the result can be improper (e.g. i/V = (J/k^2) s for an ideal motor)."""
        if self.improper(out, inp):
            return self._tf_improper(out, inp, minimal, tol)
        A, B, C, D = self.A, self.B[:, [inp]], self.C[[out], :], self.D[[out]][:, [inp]]
        if minimal and A.shape[0]:
            # python-control's ss minreal needs slycot, which is usually not installed
            A, B, C = minimal_realization(A, B, C, tol)
        sys = ct.ss(A, B, C, D)
        if not sys.nstates:
            return ct.tf([float(np.atleast_2d(sys.D)[0, 0])], [1])
        num, den = tf_coeffs(ct.ss2tf(sys))
        if minimal:
            # rounding noise of the orthogonal transformations (e.g. 1e-14 instead of 0)
            for c in (num, den):
                c[np.abs(c) <= 1e-12 * np.abs(c).max(initial=0.0)] = 0.0
        return ct.tf(num, den)

    def _tf_improper(self, out, inp, minimal, tol):
        from scipy.signal import ss2tf
        n = self.A.shape[0]
        B1 = self.B1[:, [inp]] if self.B1 is not None else np.zeros((n, 1))
        D1 = self.D1[[out]][:, [inp]] if self.D1 is not None else np.zeros((1, 1))
        A, Bc, C = self.A, np.hstack([self.B[:, [inp]], B1]), self.C[[out], :]
        Dc = np.hstack([self.D[[out]][:, [inp]], D1])
        if minimal and n:
            A, Bc, C = minimal_realization(A, Bc, C, tol)
        if A.shape[0]:
            n0, den = ss2tf(A, Bc, C, Dc, input=0)
            n1, _den = ss2tf(A, Bc, C, Dc, input=1)
            n0, n1, den = np.atleast_1d(n0[0]), np.atleast_1d(n1[0]), np.atleast_1d(den)
        else:
            n0, n1, den = Dc[:, 0], Dc[:, 1], np.array([1.0])
        num = _trim(np.polyadd(n0, np.polymul(n1, [1.0, 0.0])))
        den = _trim(den)
        num, den = num / den[0], den / den[0]
        for c in (num, den):
            c[np.abs(c) <= 1e-12 * np.abs(c).max(initial=0.0)] = 0.0
        return ct.tf(_trim(num), den)


def _controllable_part(A, B, C, tol):
    """Orthogonal staircase reduction to the controllable subspace of (A, B)."""
    n = A.shape[0]
    scale = max(np.linalg.norm(A, 2), np.linalg.norm(B, 2))
    if scale == 0:
        return A[:0, :0], B[:0], C[:, :0]
    atol = tol * scale
    T = np.eye(n)
    k = 0
    Bk = B
    while k < n:
        U, sv, _ = np.linalg.svd(Bk, full_matrices=True)
        r = int(np.sum(sv > atol))
        if r == 0:
            break
        Tk = np.eye(n)
        Tk[k:, k:] = U
        T = T @ Tk
        k_prev, k = k, k + r
        if k >= n:
            break
        Bk = (T.T @ A @ T)[k:, k_prev:k]
    Tc = T[:, :k]
    return Tc.T @ A @ Tc, Tc.T @ B, C @ Tc


def minimal_realization(A, B, C, tol=1e-8):
    """Remove uncontrollable and unobservable modes (Kalman decomposition with
    orthogonal staircase steps, after diagonal balancing). Pure numpy: python-control's
    ``minreal`` for state space needs slycot."""
    A, B, C = (np.atleast_2d(np.asarray(M, float)) for M in (A, B, C))
    if A.shape[0] == 0:
        return A, B, C
    _, (sc, _perm) = sla.matrix_balance(A, permute=False, separate=True)
    A = A * (1.0 / sc)[:, None] * sc[None, :]
    B = B / sc[:, None]
    C = C * sc[None, :]
    A, B, C = _controllable_part(A, B, C, tol)
    if A.shape[0]:
        At, Ct, Bt = _controllable_part(A.T, C.T, B.T, tol)
        A, B, C = At.T, Bt.T, Ct.T
    return A, B, C


def linearize(cm: CompiledModel, inputs: list[str], outputs: list[str], t_op: float | None = None,
              x_op=None, overrides: dict | None = None, result=None, rel_step=1e-6) -> LinearModel:
    """Numerically exact (central differences) linearisation around an operating point.

    The operating point is the initial state at t_start, or the state of
    ``result`` (a SimResult) at time ``t_op``.
    """
    cm = cm.for_overrides(overrides)   # recompiles when a built-in parameter is overridden
    p = cm.param_vector(overrides)
    s = cm.settings
    t0 = float(s.get("t_start", 0.0)) if t_op is None else float(t_op)
    notes = []
    if x_op is not None:
        x0 = np.asarray(x_op, dtype=float)
    elif result is not None and t_op is not None:
        x0 = np.array([result.at(n, t0) for n in cm.state_names])
    else:
        x0 = cm.initial_state(p, t0)
    u0, du0 = cm.input_values(t0, p)
    u0, du0 = np.asarray(u0, float), np.zeros(len(du0))
    nd = sum(len(b.outs) for b in cm.dblocks)
    d0 = np.zeros(nd)
    if result is not None and t_op is not None and nd:
        k = 0
        for b in cm.dblocks:
            for sym in b.outs:
                d0[k] = result.at(sym.name, t0)
                k += 1
    if cm.dblocks:
        notes.append("discrete blocks are held at their current output (not part of the linear model)")
    try:
        in_idx = [cm.source_names.index(n) for n in inputs]
    except ValueError as err:
        raise CompileError(f"unknown input: {err}") from None
    try:
        out_idx = [cm.obs_names.index(n) for n in outputs]
    except ValueError as err:
        raise CompileError(f"unknown output: {err}") from None

    def f(x, uv, duv=None):
        u = u0.copy()
        u[in_idx] = uv
        du = du0.copy()
        if duv is not None:
            du[in_idx] = duv
        return cm.xdot(t0, x, list(u), list(du), d0, p)

    def g(x, uv, duv=None):
        u = u0.copy()
        u[in_idx] = uv
        du = du0.copy()
        if duv is not None:
            du[in_idx] = duv
        xd, dl = cm.xdot(t0, x, list(u), list(du), d0, p, return_dl=True)
        ob = cm.observe_all(t0, x, dl, list(u), list(du), d0, p)
        return np.asarray([ob[i] for i in out_idx], dtype=float)

    uv0 = u0[in_idx]
    n, m, q = len(x0), len(in_idx), len(out_idx)
    A = np.zeros((n, n))
    B = np.zeros((n, m))
    C = np.zeros((q, n))
    D = np.zeros((q, m))
    for j in range(n):
        h = rel_step * max(1.0, abs(x0[j]))
        xp, xm = x0.copy(), x0.copy()
        xp[j] += h
        xm[j] -= h
        A[:, j] = (f(xp, uv0) - f(xm, uv0)) / (2 * h)
        C[:, j] = (g(xp, uv0) - g(xm, uv0)) / (2 * h)
    for j in range(m):
        h = rel_step * max(1.0, abs(uv0[j]))
        up, um = uv0.copy(), uv0.copy()
        up[j] += h
        um[j] -= h
        B[:, j] = (f(x0, up) - f(x0, um)) / (2 * h)
        D[:, j] = (g(x0, up) - g(x0, um)) / (2 * h)
    for M in (A, B, C, D):
        M[np.abs(M) < 1e-11 * max(1.0, np.abs(M).max(initial=0))] = 0.0
    # inputs that are differentiated inside the model: derivative feedthrough
    B1, D1 = np.zeros((n, m)), np.zeros((q, m))
    for j, i in enumerate(in_idx):
        src = cm.sources[i]
        if not any(T.has(src.sym) for T in cm.targets_full):
            continue
        dz = np.zeros(m)
        e = dz.copy()
        e[j] = 1.0
        # linear in du: one-sided difference with a unit step is exact
        B1[:, j] = f(x0, uv0, e) - f(x0, uv0, dz)
        D1[:, j] = g(x0, uv0, e) - g(x0, uv0, dz)
        for M in (B1, D1):
            M[np.abs(M) < 1e-11 * max(1.0, np.abs(M).max(initial=0))] = 0.0
        if np.any(B1[:, j]) or np.any(D1[:, j]):
            notes.append(f"{src.sym.name} is differentiated inside the model: its transfer functions "
                         "contain s-terms of the input (improper); the state-space matrices A, B, C, D "
                         "do not include them")
    return LinearModel(A, B, C, D, list(cm.state_names), list(inputs), list(outputs), t0, x0, uv0, notes,
                       B1 if np.any(B1) else None, D1 if np.any(D1) else None)


# ----------------------------------------------------------------------------
# formatting


def poly_str(c, var="s", digits=6):
    c = np.atleast_1d(np.asarray(c, dtype=float))
    n = len(c) - 1
    terms = []
    for i, a in enumerate(c):
        pw = n - i
        if abs(a) < 1e-14:
            continue
        mag = f"{abs(a):.{digits}g}"
        if pw == 0:
            t = mag
        else:
            base = var if pw == 1 else f"{var}^{pw}"
            t = base if mag == "1" else f"{mag} {base}"
        sign = "-" if a < 0 else "+"
        terms.append((sign, t))
    if not terms:
        return "0"
    out = ("-" if terms[0][0] == "-" else "") + terms[0][1]
    for sign, t in terms[1:]:
        out += f" {sign} {t}"
    return out


def _trim(c, rel=1e-9):
    c = np.atleast_1d(np.asarray(c, dtype=float))
    big = np.abs(c).max(initial=0.0)
    i = 0
    while i < len(c) - 1 and abs(c[i]) <= rel * big:
        i += 1
    return c[i:]


def tf_coeffs(sys):
    """Numerator/denominator with numerically-zero leading terms removed, monic denominator."""
    num = _trim(np.squeeze(sys.num[0][0]))
    den = _trim(np.squeeze(sys.den[0][0]))
    if den[0] not in (0.0, 1.0):
        num, den = num / den[0], den / den[0]
    return num, den


def tf_str(sys, var=None):
    var = var or ("z" if sys.dt else "s")
    num, den = tf_coeffs(sys)
    # normalise leading denominator coefficient to 1
    if den[0] not in (0, 1):
        num, den = num / den[0], den / den[0]
    return f"({poly_str(num, var)}) / ({poly_str(den, var)})"


def matlab_matrix(M):
    M = np.atleast_2d(M)
    if M.size == 0:
        # keep the shape: ss(A, [], C, []) has no inputs and ctrb(A, []) fails
        return f"zeros({M.shape[0]}, {M.shape[1]})" if any(M.shape) else "[]"
    return "[" + "; ".join(" ".join(f"{v:.10g}" for v in row) for row in M) + "]"


def matrix_text(M, digits=6):
    M = np.atleast_2d(M)
    if M.size == 0:
        return "[]"
    return "[" + "; ".join(" ".join(f"{v:.{digits}g}" for v in row) for row in M) + "]"


# ----------------------------------------------------------------------------
# analysis helpers


def root_locus_gain(sys, s_point: complex) -> float:
    """Gain k that puts a closed-loop pole of k*H/(1+k*H) at s_point."""
    num, den = tf_coeffs(sys)
    nv = np.polyval(num, s_point)
    if abs(nv) == 0:
        return float("inf")
    k = -np.polyval(den, s_point) / nv
    return float(np.real(k))


def root_locus(sys, kmax=None, npts=400):
    """Closed-loop pole branches for k in [0, kmax] (log spaced)."""
    num, den = tf_coeffs(sys)
    if kmax is None:
        # heuristic: gain that moves poles well beyond the open-loop features
        scale = max(1.0, np.abs(np.roots(den)).max(initial=1.0)) if len(den) > 1 else 1.0
        nlead = num[np.nonzero(np.abs(num) > 1e-14)[0][0]] if np.any(np.abs(num) > 1e-14) else 1.0
        kmax = 1e3 * scale ** max(1, len(den) - len(np.trim_zeros(num, "f"))) / max(abs(nlead), 1e-12)
    ks = np.concatenate([[0], np.logspace(np.log10(kmax) - 8, np.log10(kmax), npts)])
    nd = len(den) - 1
    branches = np.full((len(ks), nd), np.nan + 0j)
    prev = None
    for i, k in enumerate(ks):
        poly = np.polyadd(den, k * num)
        r = np.roots(poly) if len(np.trim_zeros(poly, "f")) > 1 else np.array([])
        r = np.concatenate([r, np.full(nd - len(r), np.nan + 0j)])
        if prev is not None:
            # keep branch continuity
            order = []
            avail = list(range(nd))
            for pv in prev:
                if not avail:
                    break
                j = min(avail, key=lambda a: abs(r[a] - pv) if np.isfinite(r[a]) else np.inf)
                order.append(j)
                avail.remove(j)
            r = r[order + avail]
        branches[i] = r
        prev = r
    return ks, branches


def discretize(sys, ts: float, method: str = "euler"):
    """s -> z conversion. method: euler (forward), backward, tustin, zoh, foh, matched."""
    m = method.lower()
    table = {"euler": "euler", "forward": "euler", "forward euler": "euler",
             "backward": "backward_diff", "backward euler": "backward_diff",
             "tustin": "tustin", "bilinear": "tustin", "zoh": "zoh", "foh": "foh", "matched": "matched"}
    if m not in table:
        raise ValueError(f"unknown method {method}")
    if table[m] == "matched":
        return _c2d_matched(sys, ts)
    return ct.sample_system(sys, ts, method=table[m])


def _c2d_matched(sys, ts):
    """Pole-zero matching like MATLAB's c2d(..., 'matched').

    Poles and finite zeros map as z = exp(s Ts); n - m - 1 zeros at infinity map to
    z = -1 (one sample of delay is kept); the gain matches the DC gain, or for poles/
    zeros at s = 0 the low-frequency asymptote (python-control's version returns NaN
    for an integrator and adds no zeros at z = -1).
    """
    if not sys.issiso():
        raise ValueError("matched discretisation is only defined for SISO systems")
    num, den = tf_coeffs(sys)

    def split(c):
        c = np.atleast_1d(np.asarray(c, float))
        big = np.abs(c).max(initial=0.0)
        k0 = 0
        while k0 < len(c) - 1 and abs(c[len(c) - 1 - k0]) <= 1e-12 * big:
            k0 += 1
        c = c[:len(c) - k0]
        return k0, (np.roots(c) if len(c) > 1 else np.array([])), c[0]

    if not np.any(num):
        return ct.tf([0.0], [1.0], ts)
    nz0, zs, kn = split(num)
    np0, ps, kd = split(den)
    nadd = max(len(den) - len(num) - 1, 0)
    zz = np.concatenate([np.exp(zs * ts), np.ones(nz0), -np.ones(nadd)])
    pz = np.concatenate([np.exp(ps * ts), np.ones(np0)])
    # low-frequency gain of H(s) * s^(np0 - nz0) without the origin factors
    g_s = kn / kd * np.prod(-zs) / np.prod(-ps)
    g_z = np.prod(1 - np.exp(zs * ts)) * 2.0 ** nadd / np.prod(1 - np.exp(ps * ts)) / ts ** (np0 - nz0)
    k = np.real(g_s / g_z)
    numd = np.real(k * np.poly(zz)) if len(zz) else np.array([k])
    dend = np.real(np.poly(pz)) if len(pz) else np.array([1.0])
    return ct.tf(numd, dend, ts)


def stability_margins(sys):
    gm, pm, wcg, wcp = ct.margin(sys)
    return {"gain_margin": gm, "phase_margin": pm, "w_gain_crossover": wcp, "w_phase_crossover": wcg}


def loop_margins(num, den):
    """Gain/phase margin of the loop num/den from the exact crossover frequencies.

    Returns {"gm": gain margin [dB], "pm": phase margin [deg], "wg": phase-crossover
    frequency (where gm is read), "wp": gain-crossover frequency (where pm is read)}.
    With several crossovers the smallest margins are reported (like MATLAB's margin);
    a phase of -180 deg at w = 0 (negative DC gain) counts as a phase crossover.
    """
    out = {"gm": np.inf, "pm": np.inf, "wg": np.nan, "wp": np.nan}
    num = np.atleast_1d(np.asarray(num, float))
    den = np.atleast_1d(np.asarray(den, float))
    if not np.any(num) or not np.any(den):
        return out
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            gm, pm, _sm, wpc, wgc, _wms = ct.stability_margins(ct.tf(num, den), returnall=True)
        except Exception:
            return out
    gm, wpc = np.atleast_1d(gm).astype(float), np.atleast_1d(wpc).astype(float)
    pm, wgc = np.atleast_1d(pm).astype(float), np.atleast_1d(wgc).astype(float)
    ok = np.isfinite(gm) & (gm > 0) & np.isfinite(wpc)
    if np.any(ok):
        gdb = 20 * np.log10(gm[ok])
        i = int(np.argmin(np.abs(gdb)))
        out["gm"], out["wg"] = float(gdb[i]), float(wpc[ok][i])
    ok = np.isfinite(pm) & np.isfinite(wgc)
    if np.any(ok):
        pmw = (pm[ok] + 180.0) % 360.0 - 180.0
        i = int(np.argmin(np.abs(pmw)))
        out["pm"], out["wp"] = float(pmw[i]), float(wgc[ok][i])
    return out


def step_info(sys, T=None):
    try:
        return ct.step_info(sys, T)
    except Exception:
        return {}


# ----------------------------------------------------------------------------
# state feedback / observer design


def ctrb_rank(A, B):
    return int(np.linalg.matrix_rank(ct.ctrb(A, B)))


def obsv_rank(A, C):
    return int(np.linalg.matrix_rank(ct.obsv(A, C)))


def place(A, B, poles):
    return np.atleast_2d(ct.place(A, B, poles))


def observer_gain(A, C, poles):
    return np.atleast_2d(ct.place(A.T, C.T, poles)).T


def lqr(A, B, Q, R, N=None):
    Q, R = np.atleast_2d(Q), np.atleast_2d(R)
    if N is None:
        P = sla.solve_continuous_are(A, B, Q, R)
        K = np.linalg.solve(R, B.T @ P)
    else:
        P = sla.solve_continuous_are(A, B, Q, R, s=N)
        K = np.linalg.solve(R, B.T @ P + N.T)
    E = np.linalg.eigvals(A - B @ K)
    return K, P, E


def dlqr(A, B, Q, R):
    Q, R = np.atleast_2d(Q), np.atleast_2d(R)
    P = sla.solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K, P, np.linalg.eigvals(A - B @ K)


def bryson(max_states, max_inputs):
    """Bryson's rule: Q = diag(1/x_max^2), R = diag(1/u_max^2)."""
    q = [0.0 if (m is None or m == 0 or not np.isfinite(m)) else 1.0 / m ** 2 for m in max_states]
    r = [1.0 / m ** 2 for m in max_inputs]
    return np.diag(q), np.diag(r)


def observer_ss(A, B, C, L, D=None):
    """Luenberger observer as a state-space block: inputs [u; y], outputs x_hat.

    x_hat' = A x_hat + B u + L (y - C x_hat - D u)
    """
    n = A.shape[0]
    Ao = A - L @ C
    Bu = B if D is None or not np.any(D) else B - L @ np.atleast_2d(D)
    Bo = np.hstack([Bu, L])
    Co = np.eye(n)
    Do = np.zeros((n, Bo.shape[1]))
    return Ao, Bo, Co, Do


def _mstrs(names):
    """MATLAB cell-array items: 'a', 'b' (quotes doubled)."""
    return ", ".join("'" + str(n).replace("'", "''") + "'" for n in names)


def matlab_script(lm: LinearModel, name="sys") -> str:
    lines = [
        "% Linear model exported from Bondsim",
        f"% states:  {', '.join(lm.states)}",
        f"% inputs:  {', '.join(lm.inputs)}",
        f"% outputs: {', '.join(lm.outputs)}",
        f"% operating point: t = {lm.op_time:g} s",
        f"A = {matlab_matrix(lm.A)};",
        f"B = {matlab_matrix(lm.B)};",
        f"C = {matlab_matrix(lm.C)};",
        f"D = {matlab_matrix(lm.D)};",
        f"{name} = ss(A, B, C, D);",
        f"{name}.StateName = {{{_mstrs(lm.states)}}};",
        f"{name}.InputName = {{{_mstrs(lm.inputs)}}};",
        f"{name}.OutputName = {{{_mstrs(lm.outputs)}}};",
        f"G = tf({name})",
        "fprintf('controllability rank %d of %d\\n', rank(ctrb(A,B)), size(A,1));",
        "fprintf('observability rank %d of %d\\n', rank(obsv(A,C)), size(A,1));",
        "% K = place(A, B, [-5 -6 -7 -8]);        % pole placement",
        "% K = lqr(A, B, diag([1 1 1 1]), 1);      % LQR",
        "% L = place(A', C', [-20 -21 -22 -23])';  % observer gain",
    ]
    return "\n".join(lines) + "\n"
