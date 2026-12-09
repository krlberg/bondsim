"""Export a model (or a controller submodel) as plain C99 code with a C++ wrapper.

The generated code has no dependencies besides <math.h>:

* ``<name>.h / <name>.c``  the model: ``<name>_initialize``, ``<name>_step(m, dt)``
  (fixed-step RK4 for continuous states, discrete blocks updated exactly at their
  sample times), ``<name>_outputs``;
* ``<name>.hpp``           a small C++ class around it;
* ``main.c`` + ``Makefile`` a test harness that prints a CSV (compare with the
  simulator in Bondsim).

Inputs of the exported code are the *unconnected* signal input ports of the
exported (sub)model; outputs are its signal output ports, or a chosen list of
variables.
"""
from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass

import numpy as np
import sympy as sp
from sympy.printing.c import C99CodePrinter

from . import expr as ex
from . import model as mdl
from .compiler import CompiledModel, CompileError, _deps_closure, compile_project, tdiff


class _CPrinter(C99CodePrinter):
    def _print_Symbol(self, e):
        return e.name

    def _print_Heaviside(self, e):
        a = self._print(e.args[0])
        h0 = self._print(e.args[1]) if len(e.args) > 1 else "0.5"
        return f"(({a}) > 0 ? 1.0 : (({a}) == 0 ? {h0} : 0.0))"

    def _print_DiracDelta(self, e):
        return "0.0"

    def _print_sign(self, e):
        a = self._print(e.args[0])
        return f"((double)((({a}) > 0) - (({a}) < 0)))"

    def _print_Rational(self, e):
        return f"({float(e.p)!r}/{float(e.q)!r})"

    def _print_Integer(self, e):
        return f"{int(e)}.0"

    def _print_BooleanTrue(self, e):
        return "1"

    def _print_BooleanFalse(self, e):
        return "0"


_PR = _CPrinter()


@dataclass
class ExportResult:
    files: dict            # filename -> text
    name: str
    inputs: list
    outputs: list
    params: list
    warnings: list


# <name>_t would clash with a typedef of <math.h>, <stdio.h> or <stdlib.h>
_STD_TYPEDEFS = {"double", "float", "div", "ldiv", "lldiv", "size", "wchar", "fpos", "ptrdiff", "ssize",
                 "off", "va_list", "max_align", "mbstate"}


def _cident(name: str) -> str:
    s = re.sub(r"\W", "_", name, flags=re.ASCII)   # 'ω' is a word character for Python, not for C
    if not s or s[0].isdigit():
        s = "m_" + s
    if s in _STD_TYPEDEFS or s.startswith("__"):
        s = s.strip("_") + "_model" if s.strip("_") else "model"
    return s


def subproject(project: mdl.Project, path: str | None) -> mdl.Project:
    """A project whose main diagram is the active implementation of submodel ``path``."""
    if not path:
        return project
    comp, _dg = mdl.find_path(project, path)
    if comp is None or not comp.is_submodel:
        raise CompileError(f"'{path}' is not a submodel")
    sub = mdl.Project(copy.deepcopy(comp.active_diagram()), dict(project.settings),
                      copy.deepcopy(project.globals), path=project.path)
    # parameters of the submodel and its parents become globals (inner wins)
    names = {g["name"] for g in sub.globals}
    parts = path.split(".")
    chain = []
    for i in range(len(parts), 0, -1):
        c, _ = mdl.find_path(project, ".".join(parts[:i]))
        if c is not None and c.is_submodel:
            chain.append(c)
    for c in chain:
        for k, v in c.params.items():
            if k not in names:
                sub.globals.append({"name": k, "value": v})
                names.add(k)
    return sub


def export_c(project: mdl.Project, name: str = "model", submodel: str | None = None,
             outputs: list[str] | None = None, max_step: float | None = None) -> ExportResult:
    proj = subproject(project, submodel)
    cm = compile_project(proj)
    return generate(cm, proj, _cident(name), outputs, max_step)


def generate(cm: CompiledModel, proj: mdl.Project, name: str, outputs=None, max_step=None) -> ExportResult:
    warnings = []
    ext = [i for i, s in enumerate(cm.sources) if s.external]
    numeric = [i for i, s in enumerate(cm.sources) if s.expr is None and not s.external]
    for i in numeric:
        warnings.append(f"{cm.sources[i].sym.name}: noise/data-file sources are not exported (value 0)")
    for i in ext:
        src = cm.sources[i]
        if any(T.has(src.sym) for T in cm.targets_full):
            warnings.append(f"{src.sym.name}: this input is differentiated inside the model, but the exported "
                            "code does not know its derivative (taken as 0); filter it first, e.g. "
                            "s/(tau s + 1) instead of a pure differentiator")
    if outputs is None:
        outs = [n for n in cm.obs_names if re.fullmatch(r"[^.]+\.outer", n) and
                any(c.type == "SignalOutPort" and c.name == n.split(".")[0]
                    for c in proj.main.components.values())]
        if not outs:
            outs = list(cm.state_names)
    else:
        outs = list(outputs)
        missing = [o for o in outs if o not in cm.observables]
        if missing:
            raise CompileError("unknown output variable(s): " + ", ".join(missing))
    in_names = [cm.sources[i].path.split(".")[-1] if cm.sources[i].name == "value" else cm.sources[i].sym.name
                for i in ext]
    out_names = [o[:-6] if o.endswith(".outer") else o for o in outs]

    n, m_dl = len(cm.states), len(cm.dl_syms)
    nsrc = len(cm.sources)
    nd = sum(len(b.outs) for b in cm.dblocks)
    nb = len(cm.dblocks)
    npar = len(cm.param_keys)
    nxd = sum(b.A.shape[0] for b in cm.dblocks)
    pv = cm.param_vector()
    H = name.upper()

    # symbol mapping for C
    smap = {}
    for i, st in enumerate(cm.states):
        smap[st.sym] = f"x[{i}]"
    for i, s in enumerate(cm.dl_syms):
        smap[s] = f"dl[{i}]"
    for i, src in enumerate(cm.sources):
        smap[src.sym] = f"u[{i}]"
        smap[src.dsym] = f"du[{i}]"
    k = 0
    for b in cm.dblocks:
        for s in b.outs:
            smap[s] = f"m->d[{k}]"
            k += 1
    for i, key in enumerate(cm.param_keys):
        smap[cm.param_table.symbol(key)] = f"m->p[{i}]"
    smap[ex.T] = "t"
    for i, (s, _e) in enumerate(cm.assignments):
        smap[s] = f"a{i}"

    def cexpr(e):
        e = sp.sympify(e)
        rep = {s: sp.Symbol(smap[s]) for s in e.free_symbols if s in smap}
        miss = [s for s in e.free_symbols if s not in smap]
        if miss:
            raise CompileError("cannot export: unresolved " + ", ".join(map(str, miss)))
        return _PR.doprint(e.xreplace(rep))

    def body(exprs, targets):
        need = _deps_closure(cm._assign_idx, cm.assignments, exprs)
        lines = [f"    const double a{i} = {cexpr(cm.assignments[i][1])};" for i in need]
        for tgt, e in zip(targets, exprs):
            lines.append(f"    {tgt} = {cexpr(e)};")
        return "\n".join(lines)

    sig = f"const {name}_t *m, double t, const double *x, const double *dl, const double *u, const double *du"
    funcs = []
    funcs.append(f"static void rhs({sig}, double *xdot)\n{{\n"
                 + body([st.der for st in cm.states], [f"xdot[{i}]" for i in range(n)])
                 + "\n    (void)m; (void)t; (void)x; (void)dl; (void)u; (void)du; (void)xdot;\n}")
    # derivative unknowns
    G_exprs, c_exprs = [], []
    xs = [st.sym for st in cm.states]
    for T in cm.targets_full:
        G_exprs.extend(tdiff(T, xv) for xv in xs)
        cv = tdiff(T, ex.T)
        for src in cm.sources:
            if T.has(src.sym):
                cv += tdiff(T, src.sym) * src.dsym
        c_exprs.append(cv)
    funcs.append("#if NDL > 0  /* only needed for derivative unknowns */\n"
                 f"static void dmat({sig}, double *G, double *c)\n{{\n"
                 + body(G_exprs + c_exprs, [f"G[{i}]" for i in range(len(G_exprs))] +
                        [f"c[{i}]" for i in range(len(c_exprs))])
                 + "\n    (void)m; (void)t; (void)x; (void)dl; (void)u; (void)du; (void)G; (void)c;\n}\n#endif")
    dinp_exprs = [e for b in cm.dblocks for e in b.inputs]
    funcs.append("#if NB > 0  /* inputs of the discrete blocks */\n"
                 f"static void dinp({sig}, double *v)\n{{\n"
                 + body(dinp_exprs, [f"v[{i}]" for i in range(len(dinp_exprs))])
                 + "\n    (void)m; (void)t; (void)x; (void)dl; (void)u; (void)du; (void)v;\n}\n#endif")
    funcs.append(f"static void outp({sig}, double *y)\n{{\n"
                 + body([cm.observables[o] for o in outs], [f"y[{i}]" for i in range(len(outs))])
                 + "\n    (void)m; (void)t; (void)x; (void)dl; (void)u; (void)du; (void)y;\n}")
    # sources
    src_lines = []
    for i, src in enumerate(cm.sources):
        if src.external:
            j = ext.index(i)
            src_lines.append(f"    u[{i}] = m->u[{j}]; du[{i}] = 0.0;")
        elif src.expr is not None:
            src_lines.append(f"    u[{i}] = {cexpr(src.expr)}; du[{i}] = {cexpr(tdiff(src.expr, ex.T))};")
        else:
            src_lines.append(f"    u[{i}] = 0.0; du[{i}] = 0.0;  /* not exported */")
    brk_exprs = list(getattr(cm, "break_exprs", []))
    if brk_exprs:
        # times of steps in the inputs: integrate up to them, as the simulator does
        funcs.append(f"static void breaks(const {name}_t *m, double *tb)\n{{\n"
                     + "\n".join(f"    tb[{i}] = {cexpr(e)};" for i, e in enumerate(brk_exprs))
                     + "\n}")
    funcs.append(f"static void sources(const {name}_t *m, double t, double *u, double *du)\n{{\n"
                 + "\n".join(src_lines) + "\n    (void)m; (void)t; (void)u; (void)du;\n}")
    init_lines = []
    for i, st in enumerate(cm.states):
        init_lines.append(f"    m->x[{i}] = {cexpr(st.init)};")
    funcs.append(f"static void init_states({name}_t *m, double t, const double *u)\n{{\n"
                 + "\n".join(init_lines) + "\n    (void)m; (void)t; (void)u;\n}")

    def carr(vals):
        vals = list(vals) or [0.0]
        return "{" + ", ".join(repr(float(v)) for v in vals) + "}"

    blocks = []
    xoff = 0
    doff = 0
    ioff = 0
    for b in cm.dblocks:
        nbx, nbu, nby = b.A.shape[0], len(b.inputs), len(b.outs)
        blocks.append(dict(nx=nbx, nu=nbu, ny=nby, xoff=xoff, doff=doff, ioff=ioff, ts=b.ts,
                           A=b.A.ravel(), B=b.B.ravel(), C=b.C.ravel(), D=b.D.ravel(), x0=b.x0))
        xoff += nbx
        doff += nby
        ioff += nbu
    gts = float(cm.settings.get("discrete_ts", 0.0005))
    hmax = float(max_step or cm.settings.get("step", 1e-3))
    S = lambda v: max(v, 1)  # noqa: E731

    header = f"""/* {name}.h - generated by Bondsim. Do not edit; re-export instead. */
#ifndef {H}_H
#define {H}_H

#ifdef __cplusplus
extern "C" {{
#endif

#define {H}_NX {n}      /* continuous states */
#define {H}_NU {len(ext)}      /* inputs  */
#define {H}_NY {len(outs)}      /* outputs */
#define {H}_NP {npar}      /* parameters */

typedef struct {{
    double t;                 /* model time [s] */
    double x[{S(n)}];          /* continuous states */
    double d[{S(nd)}];          /* outputs of discrete blocks (held) */
    double xd[{S(nxd)}];         /* states of discrete blocks */
    double next_sample[{S(nb)}];
    double n_samples[{S(nb)}];   /* samples taken; next sample at t0 + n * ts (no drift) */
    double t0;                /* start time (initialize) */
    double p[{S(npar)}];          /* parameters (defaults set by initialize; may be changed) */
    double u[{S(len(ext))}];          /* inputs: set before calling step */
    double y[{S(len(outs))}];          /* outputs: valid after step/outputs */
    double max_step;          /* largest internal RK4 step [s] */
}} {name}_t;

void {name}_initialize({name}_t *m, double t0);
void {name}_step({name}_t *m, double dt);
void {name}_outputs({name}_t *m);

extern const char *const {name}_input_names[];
extern const char *const {name}_output_names[];
extern const char *const {name}_state_names[];
extern const char *const {name}_param_names[];

#ifdef __cplusplus
}}
#endif
#endif
"""
    qnames = lambda lst: "{" + ", ".join('"' + s.replace('\\', '\\\\').replace('"', "'").replace('??', '?\\?') + '"' for s in (lst or ["-"])) + "}"  # noqa: E731
    dblock_code = []
    for bi, b in enumerate(blocks):
        ts = gts if b["ts"] is None else b["ts"]
        ft = int(bool(b["D"].size) and bool(np.any(b["D"] != 0)))
        dblock_code.append(f"    {{ {b['nx']}, {b['nu']}, {b['ny']}, {b['xoff']}, {b['doff']}, {b['ioff']}, {ft}, {ts!r},\n"
                           f"      {carr(b['A'])}, {carr(b['B'])}, {carr(b['C'])}, {carr(b['D'])}, {carr(b['x0'])} }}")
    from .simulator import _dblock_order
    # outputs of blocks without feedthrough (y = C x) are set before any input is read,
    # so only feedthrough blocks impose an order (as in the simulator)
    border = _dblock_order(cm, feedthrough_only=True) if cm.dblocks else [0]
    maxdim = max([1] + [max(b["nx"], b["nu"], b["ny"]) for b in blocks])
    maxsz = max([1] + [b[k].size for b in blocks for k in ("A", "B", "C", "D")])
    src = f"""/* {name}.c - generated by Bondsim from '{os.path.basename(proj.path or "untitled").replace('*/', '* /')}'. */
#include <math.h>
#include <string.h>
#include "{name}.h"

#ifndef M_PI    /* not part of strict C99 (gcc -std=c99 on Linux leaves it out) */
#define M_PI 3.14159265358979323846
#endif

#define NX {n}
#define NDL {m_dl}
#define NSRC {nsrc}
#define NB {nb}
#define NDIN {len(dinp_exprs)}
#define NY {len(outs)}
#define NBRK {len(brk_exprs)}

const char *const {name}_input_names[] = {qnames(in_names)};
const char *const {name}_output_names[] = {qnames(out_names)};
const char *const {name}_state_names[] = {qnames(cm.state_names)};
const char *const {name}_param_names[] = {qnames(cm.param_keys)};
static const double default_params[] = {carr(pv)};

typedef struct {{ int nx, nu, ny, xoff, doff, ioff, ft; double ts;
                 double A[{maxsz}], B[{maxsz}], C[{maxsz}], D[{maxsz}], x0[{maxdim}]; }} dblock_t;
#if NB > 0
static const int border[{S(nb)}] = {{{", ".join(str(i) for i in border)}}};  /* update order */
#endif
static const dblock_t dblocks[{S(nb)}] = {{
{(",\n".join(dblock_code)) if dblock_code else "    { 0, 0, 0, 0, 0, 0, 0, 1.0, {0}, {0}, {0}, {0}, {0} }"}
}};

{chr(10).join(funcs)}

#if NDL > 0
/* small dense solver (Gaussian elimination with partial pivoting) */
static void solve(int nn, double *A, double *b)
{{
    for (int k = 0; k < nn; k++) {{
        int piv = k;
        for (int i = k + 1; i < nn; i++) if (fabs(A[i*nn+k]) > fabs(A[piv*nn+k])) piv = i;
        if (piv != k) {{
            for (int j = 0; j < nn; j++) {{ double tmp = A[k*nn+j]; A[k*nn+j] = A[piv*nn+j]; A[piv*nn+j] = tmp; }}
            double tmp = b[k]; b[k] = b[piv]; b[piv] = tmp;
        }}
        for (int i = k + 1; i < nn; i++) {{
            double f = A[i*nn+k] / A[k*nn+k];
            for (int j = k; j < nn; j++) A[i*nn+j] -= f * A[k*nn+j];
            b[i] -= f * b[k];
        }}
    }}
    for (int k = nn - 1; k >= 0; k--) {{
        double s = b[k];
        for (int j = k + 1; j < nn; j++) s -= A[k*nn+j] * b[j];
        b[k] = s / A[k*nn+k];
    }}
}}
#endif

/* state derivative, resolving derivative unknowns (dl = G*xdot + c) */
static void xdot_full(const {name}_t *m, double t, const double *x, const double *u, const double *du,
                      double *xdot, double *dl)
{{
#if NDL == 0
    rhs(m, t, x, dl, u, du, xdot);
#else
    double h0[NX > 0 ? NX : 1], Hm[(NX > 0 ? NX : 1) * NDL], G[NDL * (NX > 0 ? NX : 1)], c[NDL];
    double M[NDL * NDL], r[NDL], e[NDL];
    memset(e, 0, sizeof e);
    rhs(m, t, x, e, u, du, h0);
    for (int k = 0; k < NDL; k++) {{
        double hk[NX > 0 ? NX : 1];
        memset(e, 0, sizeof e); e[k] = 1.0;
        rhs(m, t, x, e, u, du, hk);
        for (int i = 0; i < NX; i++) Hm[i*NDL+k] = hk[i] - h0[i];
    }}
    memset(e, 0, sizeof e);
    dmat(m, t, x, e, u, du, G, c);
    for (int i = 0; i < NDL; i++) {{
        r[i] = c[i];
        for (int j = 0; j < NX; j++) r[i] += G[i*NX+j] * h0[j];
        for (int k = 0; k < NDL; k++) {{
            double s = 0.0;
            for (int j = 0; j < NX; j++) s += G[i*NX+j] * Hm[j*NDL+k];
            M[i*NDL+k] = (i == k ? 1.0 : 0.0) - s;
        }}
    }}
    solve(NDL, M, r);
    for (int i = 0; i < NDL; i++) dl[i] = r[i];
    for (int i = 0; i < NX; i++) {{
        xdot[i] = h0[i];
        for (int k = 0; k < NDL; k++) xdot[i] += Hm[i*NDL+k] * dl[k];
    }}
#endif
}}

#if NX > 0
static void derivs(const {name}_t *m, double t, const double *x, double *xdot, double seg)
{{
    double u[NSRC > 0 ? NSRC : 1], du[NSRC > 0 ? NSRC : 1], dl[NDL > 0 ? NDL : 1];
    /* inputs are continuous inside a segment: at its end use the value just before
       (a step at the end of the segment belongs to the next one) */
    if (t >= seg) t = nextafter(seg, -HUGE_VAL);
    sources(m, t, u, du);
    xdot_full(m, t, x, u, du, xdot, dl);
}}
#endif

static void sample_blocks({name}_t *m)
{{
#if NB > 0
    /* same three phases as the Python simulator:
       1. blocks without feedthrough: y[k] = C x[k] (known before any input is read)
       2. in feedthrough order: read u[k] (with the outputs set so far), y[k] = C x + D u
       3. x[k+1] = A x[k] + B u[k] */
    int due[NB];
    double uin[NDIN > 0 ? NDIN : 1] = {{0}};
    const double tol = 1e-9 * (1.0 + fabs(m->t));
    for (int bi = 0; bi < NB; bi++) {{
        const dblock_t *b = &dblocks[bi];
        due[bi] = fabs(m->next_sample[bi] - m->t) <= tol;
        /* sample exactly at t0 + n ts: m->t (a sum of dt) may be a few ulps short */
        if (due[bi] && m->next_sample[bi] > m->t) m->t = m->next_sample[bi];
        if (!due[bi] || b->ft) continue;
        const double *xs = m->xd + b->xoff;
        for (int i = 0; i < b->ny; i++) {{
            double s = 0.0;
            for (int j = 0; j < b->nx; j++) s += b->C[i*b->nx+j] * xs[j];
            m->d[b->doff + i] = s;
        }}
    }}
    for (int bo = 0; bo < NB; bo++) {{
        const int bi = border[bo];
        const dblock_t *b = &dblocks[bi];
        if (!due[bi]) continue;
        double u[NSRC > 0 ? NSRC : 1], du[NSRC > 0 ? NSRC : 1], dl[NDL > 0 ? NDL : 1];
        double xdot[NX > 0 ? NX : 1], vin[NDIN > 0 ? NDIN : 1];
        sources(m, m->t, u, du);
        xdot_full(m, m->t, m->x, u, du, xdot, dl);
        dinp(m, m->t, m->x, dl, u, du, vin);
        for (int j = 0; j < b->nu; j++) uin[b->ioff + j] = vin[b->ioff + j];
        if (!b->ft) continue;
        const double *xs = m->xd + b->xoff;
        for (int i = 0; i < b->ny; i++) {{
            double s = 0.0;
            for (int j = 0; j < b->nx; j++) s += b->C[i*b->nx+j] * xs[j];
            for (int j = 0; j < b->nu; j++) s += b->D[i*b->nu+j] * uin[b->ioff + j];
            m->d[b->doff + i] = s;
        }}
    }}
    for (int bi = 0; bi < NB; bi++) {{
        const dblock_t *b = &dblocks[bi];
        if (!due[bi]) continue;
        double *xs = m->xd + b->xoff;
        double xn[{maxdim}] = {{0.0}};
        for (int i = 0; i < b->nx; i++) {{
            double s = 0.0;
            for (int j = 0; j < b->nx; j++) s += b->A[i*b->nx+j] * xs[j];
            for (int j = 0; j < b->nu; j++) s += b->B[i*b->nu+j] * uin[b->ioff + j];
            xn[i] = s;
        }}
        for (int i = 0; i < b->nx; i++) xs[i] = xn[i];
        m->n_samples[bi] += 1.0;
        m->next_sample[bi] = m->t0 + m->n_samples[bi] * b->ts;   /* no drift from summing ts */
    }}
#else
    (void)m;
#endif
}}

void {name}_outputs({name}_t *m)
{{
    double u[NSRC > 0 ? NSRC : 1], du[NSRC > 0 ? NSRC : 1], dl[NDL > 0 ? NDL : 1], xdot[NX > 0 ? NX : 1];
    sources(m, m->t, u, du);
    xdot_full(m, m->t, m->x, u, du, xdot, dl);
    outp(m, m->t, m->x, dl, u, du, m->y);
}}

void {name}_initialize({name}_t *m, double t0)
{{
    memset(m, 0, sizeof *m);
    memcpy(m->p, default_params, sizeof default_params);
    m->t = t0;
    m->t0 = t0;
    m->max_step = {hmax!r};
    double u[NSRC > 0 ? NSRC : 1], du[NSRC > 0 ? NSRC : 1];
    sources(m, t0, u, du);
    init_states(m, t0, u);
    for (int bi = 0; bi < NB; bi++) {{
        for (int i = 0; i < dblocks[bi].nx; i++) m->xd[dblocks[bi].xoff + i] = dblocks[bi].x0[i];
        m->next_sample[bi] = t0;   /* first sample happens in the first step, with real inputs */
    }}
    {name}_outputs(m);
}}

static void rk4(const {name}_t *m, double t, double *x, double h, double seg)
{{
#if NX > 0
    double k1[NX], k2[NX], k3[NX], k4[NX], xt[NX];
    derivs(m, t, x, k1, seg);
    for (int i = 0; i < NX; i++) xt[i] = x[i] + 0.5 * h * k1[i];
    derivs(m, t + 0.5 * h, xt, k2, seg);
    for (int i = 0; i < NX; i++) xt[i] = x[i] + 0.5 * h * k2[i];
    derivs(m, t + 0.5 * h, xt, k3, seg);
    for (int i = 0; i < NX; i++) xt[i] = x[i] + h * k3[i];
    derivs(m, t + h, xt, k4, seg);
    for (int i = 0; i < NX; i++) x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
#else
    (void)m; (void)t; (void)x; (void)h; (void)seg;
#endif
}}

void {name}_step({name}_t *m, double dt)
{{
    const double t_end = m->t + dt;
    const double eps = 1e-12 * (1.0 + fabs(t_end));
    while (m->t < t_end - eps) {{
        sample_blocks(m);   /* discrete blocks due now use the inputs set before this call */
        double seg = t_end;
        for (int bi = 0; bi < NB; bi++)
            if (m->next_sample[bi] > m->t + eps && m->next_sample[bi] < seg) seg = m->next_sample[bi];
#if NBRK > 0
        {{
            double tb[NBRK];
            breaks(m, tb);
            for (int k = 0; k < NBRK; k++)
                if (tb[k] > m->t + eps && tb[k] < seg) seg = tb[k];
        }}
#endif
        double span = seg - m->t;
        int nsub = (int)ceil(span / m->max_step - 1e-9);
        if (nsub < 1) nsub = 1;
        double h = span / nsub;
        for (int s = 0; s < nsub; s++) {{
            rk4(m, m->t, m->x, h, seg);
            m->t = (s == nsub - 1) ? seg : m->t + h;
        }}
    }}
    {name}_outputs(m);
}}
"""
    hpp = f"""// {name}.hpp - C++ wrapper generated by Bondsim
#pragma once
#include "{name}.h"

class {name.capitalize()}Model {{
public:
    explicit {name.capitalize()}Model(double t0 = 0.0) {{ {name}_initialize(&m_, t0); }}
    void reset(double t0 = 0.0) {{ {name}_initialize(&m_, t0); }}
    void setInput(int i, double v) {{ m_.u[i] = v; }}
    void step(double dt) {{ {name}_step(&m_, dt); }}
    double output(int i) const {{ return m_.y[i]; }}
    double time() const {{ return m_.t; }}
    double &parameter(int i) {{ return m_.p[i]; }}
    static constexpr int numInputs = {H}_NU;
    static constexpr int numOutputs = {H}_NY;
private:
    {name}_t m_;
}};
"""
    main_c = f"""/* main.c - test harness: ./{name}_test [t_end] [dt] [input values...] > out.csv */
#include <stdio.h>
#include <stdlib.h>
#include "{name}.h"

int main(int argc, char **argv)
{{
    double t_end = argc > 1 ? atof(argv[1]) : 1.0;
    double dt = argc > 2 ? atof(argv[2]) : 0.001;
    {name}_t m;
    {name}_initialize(&m, 0.0);
    for (int i = 0; i < {H}_NU && 3 + i < argc; i++) m.u[i] = atof(argv[3 + i]);
    {name}_outputs(&m);
    printf("time");
    for (int i = 0; i < {H}_NY; i++) printf(",%s", {name}_output_names[i]);
    printf("\\n");
    long n = (long)(t_end / dt + 0.5);
    for (long k = 0; k <= n; k++) {{
        printf("%.9g", m.t);
        for (int i = 0; i < {H}_NY; i++) printf(",%.12g", m.y[i]);
        printf("\\n");
        if (k < n) {name}_step(&m, dt);
    }}
    return 0;
}}
"""
    makefile = f"""# Makefile generated by Bondsim
CC ?= cc
CFLAGS ?= -O2 -std=c99 -Wall
{name}_test: main.c {name}.c {name}.h
\t$(CC) $(CFLAGS) -o $@ main.c {name}.c -lm
clean:
\trm -f {name}_test
"""
    readme = f"""{name} - C code exported from Bondsim

Files
  {name}.h / {name}.c   model code (C99, only needs <math.h>)
  {name}.hpp            C++ wrapper class
  main.c, Makefile      test program: `make && ./{name}_test 5 0.001 > out.csv`

Use
  {name}_t m;
  {name}_initialize(&m, 0.0);
  every sample:  m.u[i] = <inputs>;  {name}_step(&m, dt);  read m.y[j]

Inputs  ({len(ext)}): {', '.join(in_names) or 'none'}
Outputs ({len(outs)}): {', '.join(out_names) or 'none'}
States  ({n}): {', '.join(cm.state_names) or 'none'}
Continuous states are integrated with RK4 (internal step <= m.max_step = {hmax:g} s);
discrete blocks update exactly at their sample times (global sample time {gts:g} s).
A sample that falls at the start of a step uses the inputs set before that step call,
so the usual real-time loop is: read sensors -> set m.u -> step(m, dt) -> write m.y.
""" + ("\nWarnings:\n" + "\n".join("  " + w for w in warnings) + "\n" if warnings else "")
    files = {f"{name}.h": header, f"{name}.c": src, f"{name}.hpp": hpp, "main.c": main_c,
             "Makefile": makefile, "README.txt": readme}
    return ExportResult(files, name, in_names, out_names, list(cm.param_keys), warnings)


def write(result: ExportResult, folder: str):
    os.makedirs(folder, exist_ok=True)
    for fn, text in result.files.items():
        with open(os.path.join(folder, fn), "w", encoding="utf-8") as fh:
            fh.write(text)
    return folder
