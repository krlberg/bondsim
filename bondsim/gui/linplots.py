"""Plot helpers for the linear-analysis windows (Bode, pole-zero / root locus,
Nyquist, time responses).  Pure matplotlib on a Qt canvas; all numbers come
from polynomial coefficients so these functions stay independent of
python-control's plotting API."""
from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QVBoxLayout, QWidget
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from ..core import linear as L

C_MAIN = "#1f5fa8"      # open loop / continuous
C_CL = "#d0661c"        # closed loop / discrete
C_REF = "#7a7a7a"
C_POLE = "#c0392b"
C_ZERO = "#1f5fa8"
C_GOOD = "#2e8b57"

RC = {
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
}


class PlotPanel(QWidget):
    """Figure + canvas + navigation toolbar."""

    def __init__(self, parent=None, figsize=(6.4, 4.2)):
        super().__init__(parent)
        self.fig = Figure(figsize=figsize, dpi=100, layout="constrained", facecolor="white")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumSize(240, 180)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setIconSize(self.toolbar.iconSize() * 0.85)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)

    def busy(self) -> bool:
        """True while the toolbar is in pan or zoom mode (clicks belong to the toolbar)."""
        return bool(str(getattr(self.toolbar, "mode", "")))

    def clear(self):
        self.fig.clear()

    def draw(self):
        self.canvas.draw_idle()

    def message(self, text: str):
        self.fig.clear()
        self.fig.text(0.5, 0.5, text, ha="center", va="center", color=C_REF, fontsize=11, wrap=True)
        self.canvas.draw_idle()


def style_axes(ax):
    ax.grid(True, which="major", alpha=0.35, linewidth=0.7)
    ax.grid(True, which="minor", alpha=0.12, linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=RC["xtick.labelsize"])


# ----------------------------------------------------------------------------- numbers


def poles_zeros(num, den):
    num = np.trim_zeros(np.asarray(num, float), "f")
    den = np.trim_zeros(np.asarray(den, float), "f")
    p = np.roots(den) if len(den) > 1 else np.array([])
    z = np.roots(num) if len(num) > 1 else np.array([])
    return p, z


def freq_range(num, den, npts=800):
    p, z = poles_zeros(num, den)
    mags = np.abs(np.concatenate([p, z]))
    mags = mags[mags > 1e-9]
    if len(mags):
        lo, hi = mags.min() / 100.0, mags.max() * 100.0
    else:
        lo, hi = 0.01, 100.0
    # make sure the gain/phase crossovers are on the plot (e.g. K/s with a small K)
    m = L.loop_margins(num, den)
    for wc in (m["wg"], m["wp"]):
        if np.isfinite(wc) and wc > 0:
            lo, hi = min(lo, wc / 10.0), max(hi, wc * 10.0)
    lo = 10 ** np.floor(np.log10(lo))
    hi = 10 ** np.ceil(np.log10(hi))
    return np.logspace(np.log10(lo), np.log10(hi), npts)


def freq_resp(num, den, w):
    s = 1j * np.asarray(w)
    return np.polyval(num, s) / np.polyval(den, s)


def phase_deg(H):
    ph = np.degrees(np.unwrap(np.angle(H)))
    if len(ph) and ph[0] > 90.0 + 1e-6:
        ph -= 360.0 * np.ceil((ph[0] - 90.0) / 360.0)
    elif len(ph) and ph[0] < -270.0 - 1e-6:
        ph += 360.0 * np.ceil((-270.0 - ph[0]) / 360.0)
    return ph


def margins(num, den, w=None):
    """Gain/phase margin at the exact crossover frequencies (``w`` is not used)."""
    return L.loop_margins(num, den)


# ----------------------------------------------------------------------------- drawing


def draw_bode(fig, curves, hz=False, show_margins=True, title=None):
    """curves: list of (num, den, label, color). Margins are drawn for the first curve."""
    fig.clear()
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    unit = "Hz" if hz else "rad/s"
    num0, den0 = curves[0][0], curves[0][1]
    w = freq_range(num0, den0)
    for num, den, _l, _c in curves[1:]:
        w2 = freq_range(num, den)
        w = np.logspace(np.log10(min(w[0], w2[0])), np.log10(max(w[-1], w2[-1])), len(w))
    x = w / (2 * np.pi) if hz else w
    for num, den, label, color in curves:
        H = freq_resp(num, den, w)
        ax1.semilogx(x, 20 * np.log10(np.maximum(np.abs(H), 1e-300)), color=color, lw=1.6, label=label)
        ax2.semilogx(x, phase_deg(H), color=color, lw=1.6, label=label)
    ax1.set_ylabel("Magnitude [dB]")
    ax2.set_ylabel("Phase [deg]")
    ax2.set_xlabel(f"Frequency [{unit}]")
    ax1.axhline(0, color=C_REF, lw=0.8, ls=":")
    ax2.yaxis.set_major_locator(_PhaseLocator())
    for ax in (ax1, ax2):
        style_axes(ax)
    info = ""
    if show_margins:
        m = margins(num0, den0, w)
        f = (1 / (2 * np.pi)) if hz else 1.0
        if np.isfinite(m["wp"]):
            xv = m["wp"] * f
            ax1.axvline(xv, color=C_GOOD, lw=0.9, ls="--")
            ax2.axvline(xv, color=C_GOOD, lw=0.9, ls="--")
            ph = phase_deg(freq_resp(num0, den0, w))
            # draw the margin bar at the branch of the plotted phase curve
            phv = np.interp(np.log10(m["wp"]), np.log10(w), ph)
            base = phv - m["pm"]
            ax2.plot([xv, xv], [base, phv], color=C_GOOD, lw=3, alpha=0.7, solid_capstyle="butt")
            ax2.axhline(base, color=C_REF, lw=0.8, ls=":")
            info += f"PM = {m['pm']:.1f}° at {xv:.4g} {unit}"
        else:
            info += "PM = ∞ (no gain crossover)"
        if np.isfinite(m["wg"]):
            xv = m["wg"] * f
            if xv > 0:   # w = 0 (negative DC gain) cannot be drawn on a log axis
                ax1.axvline(xv, color=C_POLE, lw=0.9, ls="--")
                ax2.axvline(xv, color=C_POLE, lw=0.9, ls="--")
                ax1.plot([xv, xv], [0, -m["gm"]], color=C_POLE, lw=3, alpha=0.7, solid_capstyle="butt")
            info += f"     GM = {m['gm']:.2f} dB at {xv:.4g} {unit}"
        else:
            info += "     GM = ∞ (no phase crossover)"
    ax1.set_title(title + ("\n" + info if info else "") if title else info, loc="left")
    if len(curves) > 1:
        ax1.legend(loc="best")
    ax1.set_xlim(x[0], x[-1])
    return ax1, ax2


class _PhaseLocator:
    """Phase ticks at multiples of 45/90 deg."""

    def __new__(cls):
        from matplotlib.ticker import MaxNLocator
        return MaxNLocator(nbins=7, steps=[1, 4.5, 9, 10])


def draw_pzmap(ax, num, den, branches=None, cl_poles=None, k=None, title="Pole-zero map"):
    p, z = poles_zeros(num, den)
    if branches is not None and len(branches):
        for j in range(branches.shape[1]):
            b = branches[:, j]
            ok = np.isfinite(b)
            ax.plot(b[ok].real, b[ok].imag, color=C_MAIN, lw=1.3, alpha=0.85,
                    label="root locus" if j == 0 else None)
            # direction arrow at mid branch
            idx = np.nonzero(ok)[0]
            if len(idx) > 20:
                i = idx[len(idx) // 3]
                i2 = min(i + 3, idx[-1])
                if abs(b[i2] - b[i]) > 0:
                    ax.annotate("", xy=(b[i2].real, b[i2].imag), xytext=(b[i].real, b[i].imag),
                                arrowprops=dict(arrowstyle="-|>", color=C_MAIN, lw=1.0))
    ax.plot(p.real, p.imag, "x", color=C_POLE, ms=10, mew=2.2, ls="none", label="open-loop poles")
    if len(z):
        ax.plot(z.real, z.imag, "o", mfc="none", mec=C_ZERO, ms=9, mew=2, ls="none", label="zeros")
    if cl_poles is not None and len(cl_poles):
        ax.plot(np.real(cl_poles), np.imag(cl_poles), "s", color=C_CL, ms=7, ls="none",
                label=f"closed-loop poles (k = {k:.4g})" if k is not None else "closed-loop poles")
    ax.axhline(0, color="black", lw=0.7)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_xlabel("Real axis [1/s]")
    ax.set_ylabel("Imaginary axis [rad/s]")
    ax.set_title(title, loc="left")
    style_axes(ax)
    # sensible view: open-loop features plus margin; the locus may extend further (zoom out)
    feat = np.concatenate([p, z] + ([np.asarray(cl_poles)] if cl_poles is not None and len(cl_poles) else []))
    feat = feat[np.isfinite(feat)]
    if len(feat):
        r = max(1.0, np.abs(feat).max())
        span = 1.6 * r
        xlo = min(feat.real.min(), 0) - 0.35 * span
        xhi = max(feat.real.max(), 0) + 0.35 * span
        ymax = max(np.abs(feat.imag).max(), 0.5 * (xhi - xlo) * 0.6) * 1.35
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(-ymax, ymax)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.85)


def draw_nyquist(ax, num, den, title="Nyquist diagram"):
    w = freq_range(num, den, 2000)
    w = np.logspace(np.log10(w[0]) - 1, np.log10(w[-1]) + 1, 3000)
    H = freq_resp(num, den, w)
    ok = np.isfinite(H)
    H, w = H[ok], w[ok]
    mag = np.abs(H)
    # view radius: ignore the low-frequency branch of integrators (|H| -> inf)
    p, z = poles_zeros(num, den)
    feats = np.abs(np.concatenate([p, z]))
    feats = feats[feats > 1e-9]
    ref = mag
    if np.any(np.abs(p) <= 1e-9) and len(feats):
        ref = mag[w >= feats.min()]
    ref = ref[np.isfinite(ref)]
    lim = max(1.5, ref.max() if len(ref) else 1.5)
    lim = min(lim, max(1.5, 50 * np.median(mag)))     # lightly damped / imaginary-axis poles
    vis = mag <= lim * 1.25
    Hv = np.where(vis, H, np.nan + 0j)
    ax.plot(Hv.real, Hv.imag, color=C_MAIN, lw=1.6, label="ω > 0")
    ax.plot(Hv.real, -Hv.imag, color=C_MAIN, lw=1.1, ls="--", alpha=0.7, label="ω < 0")
    # arrows along increasing frequency
    idx = np.nonzero(vis)[0]
    for frac in (0.3, 0.6):
        if len(idx) > 10:
            i = idx[int(len(idx) * frac)]
            j = min(i + 5, len(H) - 1)
            if vis[j] and abs(H[j] - H[i]) > 0:
                ax.annotate("", xy=(H[j].real, H[j].imag), xytext=(H[i].real, H[i].imag),
                            arrowprops=dict(arrowstyle="-|>", color=C_MAIN, lw=1.2))
    ax.plot([-1], [0], "+", color=C_POLE, ms=14, mew=2.2, label="−1")
    ax.axhline(0, color="black", lw=0.7)
    ax.axvline(0, color="black", lw=0.7)
    if idx.size:
        re, im = Hv.real[idx], Hv.imag[idx]
        xlo, xhi = min(re.min(), -1.2), max(re.max(), 0.2)
        yl = max(np.abs(im).max(), 0.5)
        padx = 0.08 * (xhi - xlo)
        ax.set_xlim(xlo - padx, xhi + padx)
        ax.set_ylim(-yl * 1.12, yl * 1.12)
    ax.set_xlabel("Real")
    ax.set_ylabel("Imaginary")
    ax.set_title(title, loc="left")
    style_axes(ax)
    ax.legend(loc="best", fontsize=8)


def auto_time(polesets, default=10.0):
    """Simulation horizon from the slowest stable pole of several systems."""
    tend = 0.0
    for p in polesets:
        p = np.asarray(p)
        if not len(p):
            continue
        re = p.real
        stable = re[re < -1e-9]
        unstable = re[re > 1e-9]
        if len(unstable):
            tend = max(tend, 4.0 / unstable.max())
        elif len(stable):
            t = 7.0 / np.abs(stable).min()
            # lightly damped poles: show several oscillations
            tend = max(tend, t)
        if np.any(np.abs(re) <= 1e-9):
            tend = max(tend, default if not len(stable) else 7.0 / np.abs(stable).min())
    if tend <= 0 or not np.isfinite(tend):
        tend = default
    return float(min(tend, 1e5))


def nice_ceil(x):
    if x <= 0 or not np.isfinite(x):
        return 1.0
    e = 10 ** np.floor(np.log10(x))
    for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * e >= x * 0.999:
            return m * e
    return 10 * e
