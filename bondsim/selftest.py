"""``Bondsim --selftest``: check that the engine works in this installation.

Opens, compiles and simulates the bundled examples, linearizes a DC-motor bond graph
and compares it with the analytic transfer function, and generates C code.
Prints one line per check and returns 0 when everything passed.
"""
from __future__ import annotations

import os
import tempfile
import traceback
from pathlib import Path

import numpy as np


def _motor():
    from .core import model as m
    p = m.Project()
    ids = {}
    spec = {"Se": ("Se", {"effort": "24"}), "J1": ("One", {}), "R": ("R", {"r": "2"}),
            "L": ("I", {"i": "0.16"}), "GY": ("GY", {"r": "0.6"}), "J2": ("One", {}),
            "Jw": ("I", {"i": "0.1"}), "bw": ("R", {"r": "0.1"}), "w": ("Df", {})}
    for i, (name, (typ, params)) in enumerate(spec.items()):
        c = m.new_component(p.main, typ, (i * 80, 0), name)
        c.params.update(params)
        ids[name] = c.id
    for a, b in [("Se.p", "J1.p"), ("J1.p", "R.p"), ("J1.p", "L.p"), ("J1.p", "GY.p1"),
                 ("GY.p2", "J2.p"), ("J2.p", "Jw.p"), ("J2.p", "bw.p"), ("J2.p", "w.p")]:
        an, ap = a.split(".", 1)
        bn, bp = b.split(".", 1)
        m.connect(p.main, (ids[an], ap), (ids[bn], bp))
    return p


def run(out=print) -> int:
    from . import __version__
    from .core import linear as L
    from .core import model as m
    from .core.codegen_c import export_c, write
    from .core.compiler import compile_project
    from .core.simulator import simulate

    failures = 0

    def check(name, fn):
        nonlocal failures
        try:
            msg = fn()
            out(f"ok    {name}" + (f"  ({msg})" if msg else ""))
        except Exception as exc:  # report every failure, keep going
            failures += 1
            out(f"FAIL  {name}: {exc}")
            out(traceback.format_exc())

    out(f"Bondsim {__version__} self-test")
    examples = Path(__file__).resolve().parents[1] / "examples"
    files = sorted(examples.glob("*.bsim"))
    if not files:
        failures += 1
        out(f"FAIL  no examples found in {examples}")
    for f in files:
        def ex(f=f):
            cm = compile_project(m.Project.load(str(f)))
            r = simulate(cm, m.settings_of(m.Project.load(str(f))))
            return f"{len(r.t)} points"
        check(f"example {f.stem}", ex)

    def lin():
        cm = compile_project(_motor())
        lm = L.linearize(cm, ["Se.effort"], ["w.flow"])
        num, den = L.tf_coeffs(lm.tf())
        R, Lv, k, J, b = 2, 0.16, 0.6, 0.1, 0.1
        exp = np.array([Lv * J, R * J + Lv * b, R * b + k * k])
        assert np.allclose(den / den[0], exp / exp[0], rtol=1e-6), f"denominator {den}"
        assert np.isclose(num[-1] / den[0], k / exp[0], rtol=1e-6), f"numerator {num}"
        r = simulate(cm, {"t_end": 6})
        w = r["w.flow"][-1]
        assert abs(w - k * 24 / (k * k + R * b)) < 1e-3, f"steady state {w}"
        return f"omega_ss = {w:.4f} rad/s"
    check("DC motor linearization and simulation", lin)

    def cexport():
        res = export_c(_motor(), "motor")
        with tempfile.TemporaryDirectory() as d:
            write(res, d)
            n = len(os.listdir(d))
        return f"{n} files"
    check("C code export", cexport)

    def certificates():
        # the update check needs certificates that do not depend on the build machine
        import ssl

        import certifi

        from .core.update import ssl_context
        if not os.path.isfile(certifi.where()):
            raise RuntimeError(f"certificate list missing: {certifi.where()}")
        ctx = ssl_context()
        if ctx.verify_mode != ssl.CERT_REQUIRED:
            raise RuntimeError("certificates are not checked")
        return type(ctx).__module__.split(".")[0]
    check("certificates for the update check", certificates)

    out("all checks passed" if not failures else f"{failures} check(s) failed")
    return 1 if failures else 0
