"""Import 20-sim models (.emx / .emz) into Bondsim.

The 20-sim file is XML with the model in SIDOPS text.  Every library element
carries its own equations, so elements are imported generically as ``Sidops``
components; bond-graph junctions, splitters and signal monitors are mapped to
native Bondsim parts.  Submodels keep their implementations (20-sim
"specifications").
"""
from __future__ import annotations

import os
import re
import zipfile
from dataclasses import dataclass, field

from . import model as mdl
from . import sidops


class EmxError(ValueError):
    pass


@dataclass
class Elem:
    name: str
    pos: tuple
    kind: str = "type"           # 'type' | 'knot'
    type_name: str = ""
    ports: str = ""
    impl_kind: str = ""          # 'eq' | 'bg'
    code: str = ""               # eq implementation
    diagram: "Diag | None" = None  # bg implementation
    specs: list = field(default_factory=list)   # [(spec name, Elem)]
    active: str = ""
    library: str = ""


@dataclass
class Diag:
    elems: list = field(default_factory=list)
    plugs: dict = field(default_factory=dict)   # name -> (x, y)
    connections: list = field(default_factory=list)  # (a, op, b)
    dropped: list = field(default_factory=list)      # text that could not be imported


# ----------------------------------------------------------------------------
# reading


def read_text(path: str) -> tuple[str, str]:
    """Return (sidops text, full xml text)."""
    if path.lower().endswith(".emz"):
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".emx")]
            if not names:
                raise EmxError("no .emx file inside the .emz archive")
            xml = z.read(names[0]).decode("utf-8", errors="replace")
    else:
        with open(path, encoding="utf-8", errors="replace") as fh:
            xml = fh.read()
    m = re.search(r"<Sidops><!\[CDATA\[(.*?)\]\]></Sidops>", xml, re.S)
    if not m:
        raise EmxError("this does not look like a 20-sim model (no SIDOPS section)")
    return m.group(1), xml


class _Lines:
    def __init__(self, text):
        # remove descriptions first (they may contain anything, including ';')
        text = re.sub(r"description\s+'(?:[^']|'')*'\s*;", "", text, flags=re.S)
        self.lines = [ln.strip() for ln in text.replace("\r", "").split("\n")]
        self.i = 0

    def peek(self):
        while self.i < len(self.lines) and not self.lines[self.i]:
            self.i += 1
        return self.lines[self.i] if self.i < len(self.lines) else None

    def next(self):
        ln = self.peek()
        self.i += 1
        return ln

    def eof(self):
        return self.peek() is None


def _skip_block(L: _Lines):
    """Skip an icon/type block until its matching 'end;'."""
    depth = 0
    while not L.eof():
        ln = L.next()
        if re.match(r"^(group|figures|terminals|icon)\b", ln) and not ln.endswith(";"):
            depth += 1 if ln.startswith("group") else 0
        if ln == "end;":
            if depth == 0:
                return
            depth -= 1


def _read_type(L: _Lines, header: str) -> tuple[str, str, str]:
    """header like 'type DCMotor' or "knot OneJunction" -> (kind, type, ports text)."""
    kind, _, tname = header.partition(" ")
    tname = tname.strip().strip("'")
    ports = []
    section = None
    while not L.eof():
        ln = L.next()
        if ln == "end;":
            break
        low = ln.lower()
        if low in ("ports", "restrictions", "interface"):
            section = low
            continue
        if section == "ports":
            ports.append(ln)
    return kind, tname, " ".join(ports)


def _read_eq(L: _Lines) -> str:
    out = []
    while not L.eof():
        ln = L.next()
        if "implementation_end" in ln:
            before = ln.split("implementation_end")[0]
            if before.strip():
                out.append(before)
            break
        out.append(ln)
    return "\n".join(out)


def _read_element_body(L: _Lines, el: Elem):
    """Reads type/knot, icon, implementation for one element (or one specification)."""
    while not L.eof():
        ln = L.peek()
        if re.match(r"^(type|knot)\s", ln):
            L.next()
            el.kind, el.type_name, el.ports = _read_type(L, ln)
        elif ln.startswith("icon"):
            L.next()
            _skip_block(L)
        elif ln.startswith("implementation "):
            L.next()
            kind = ln.split()[1]
            el.impl_kind = kind
            if kind == "eq":
                el.code = _read_eq(L)
            else:
                el.diagram = _read_bg(L)
            return
        elif ln in ("end;",) or ln.startswith("specification_end"):
            return
        else:
            L.next()  # unknown line (e.g. a stray description or parameters list)


def _read_bg(L: _Lines) -> Diag:
    dg = Diag()
    while not L.eof():
        ln = L.next()
        if ln.startswith("implementation_end"):
            return dg
        if ln == "submodels":
            _read_submodels(L, dg)
        elif ln == "connections":
            while not L.eof():
                c = L.next()
                if c == "end;":
                    break
                m = re.match(r"^(\S+)\s*(<=>|<->|=>|<=|->|<-|==|=|-)\s*([^\s;]+)(?:\s+[-\d.e]+)*\s*;$", c)
                if m:
                    dg.connections.append((m.group(1), m.group(2), m.group(3)))
                else:
                    dg.dropped.append(f"connection '{c}'")
        elif re.match(r"^(parameters|constants|variables|initialequations|equations)\b", ln):
            # declarations or equations of a graphical model are not supported
            sec = ln.split()[0]
            while not L.eof():
                nxt = L.peek()
                if nxt in ("submodels", "connections") or nxt.startswith("implementation_end") or \
                        re.match(r"^(parameters|constants|variables|initialequations|equations)\b", nxt):
                    break
                dg.dropped.append(f"{sec}: {L.next()}")
    return dg


def _read_submodels(L: _Lines, dg: Diag):
    while not L.eof():
        ln = L.peek()
        if ln == "end;":
            L.next()
            return
        m = re.match(r"^plug\s+(\S+)\s+([-\d.e]+)\s+([-\d.e]+)\s*;", ln)
        if m:
            L.next()
            dg.plugs[m.group(1)] = (float(m.group(2)), float(m.group(3)))
            continue
        m = re.match(r"^(\S+)\s+([-\d.e]+)\s+([-\d.e]+)\s*$", ln)
        if not m:
            L.next()
            continue
        L.next()
        el = Elem(m.group(1), (float(m.group(2)), float(m.group(3))))
        nxt = L.peek()
        if nxt and nxt.startswith("specifications"):
            L.next()
            am = re.search(r"active\s+'([^']*)'", nxt)
            el.active = am.group(1) if am else ""
            while not L.eof():
                s = L.peek()
                if s == "end;":
                    L.next()
                    break
                sm = re.match(r"^specification\s+'([^']*)'", s)
                if sm:
                    L.next()
                    spec = Elem(el.name, el.pos)
                    _read_element_body(L, spec)
                    if L.peek() and L.peek().startswith("specification_end"):
                        L.next()
                    el.specs.append((sm.group(1), spec))
                else:
                    L.next()
            if el.specs:
                first = dict(el.specs).get(el.active, el.specs[0][1])
                el.kind, el.type_name, el.ports = first.kind, first.type_name, first.ports
        else:
            _read_element_body(L, el)
        dg.elems.append(el)


def parse_emx(text: str) -> Diag:
    L = _Lines(text)
    while not L.eof():
        ln = L.next()
        if ln.startswith("implementation "):
            if ln.split()[1] == "bg":
                return _read_bg(L)
            raise EmxError("the main model is an equation model; only graphical models are supported")
    raise EmxError("no model implementation found")


# ----------------------------------------------------------------------------
# converting


@dataclass
class ImportReport:
    warnings: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)


def _count(rep, key):
    rep.counts[key] = rep.counts.get(key, 0) + 1


_IFACE = {"signal": {"in": "SignalInPort", "out": "SignalOutPort"}}


def _iface_type(decl):
    if decl["kind"] == "signal":
        return "SignalInPort" if decl["dir"] == "in" else "SignalOutPort"
    if decl["kind"] == "power":
        return "BondPort"
    if decl["kind"] == "term":
        return f"{decl['domain'].capitalize()}Port"
    return None


def _build_diagram(dg: Diag, iface_decls: list[dict], rep: ImportReport) -> mdl.Diagram:
    out = mdl.Diagram()
    for item in dg.dropped:
        rep.warnings.append(f"not imported: {item}")
    ids: dict[str, str] = {}
    special: dict[str, str] = {}   # element name -> 'splitter' | 'monitor'
    # interface components for the plugs of this level
    plug_comp: dict[str, tuple[str, dict]] = {}
    for d in iface_decls:
        names = [d["name"]]
        if d["kind"] == "term" and d.get("delta"):
            names = [d["name"] + "_high", d["name"] + "_low"]
        for n in names:
            t = _iface_type(d)
            if t is None:
                rep.warnings.append(f"port {n}: unsupported type")
                continue
            pos = dg.plugs.get(n, (0.0, 0.0))
            c = mdl.Component(t, n, pos, {})
            out.components[c.id] = c
            plug_comp[n] = (c.id, d)
    plusminus: dict[str, list] = {}
    for el in dg.elems:
        comp = _convert_elem(el, rep)
        if comp == "plusminus":
            c = mdl.Component("Sum", re.sub(r"\W", "_", el.name), el.pos, {"signs": ""})
            out.components[c.id] = c
            ids[el.name] = c.id
            plusminus[el.name] = []
            continue
        if comp in ("splitter", "monitor", "node"):
            special[el.name] = comp
            continue
        if comp is None:
            continue
        comp.name = re.sub(r"\W", "_", el.name)
        out.components[comp.id] = comp
        ids[el.name] = comp.id

    def endpoint(tok: str, role: str):
        """role: 'src' or 'dst' for signals; returns (comp id, port) or None."""
        if "\\" in tok:
            ename, port = tok.split("\\", 1)
            if ename in special:
                return ("special", ename)
            if ename in plusminus and port in ("plus", "minus"):
                plusminus[ename].append("+" if port == "plus" else "-")
                k = len(plusminus[ename])
                out.components[ids[ename]].params["signs"] = "".join(plusminus[ename])
                return (ids[ename], f"input{k}")
            cid = ids.get(ename)
            if cid is None:
                return None
            return (cid, port)
        pc = plug_comp.get(tok)
        if pc is None:
            return None
        cid, d = pc
        if d["kind"] == "signal":
            return (cid, "output" if d["dir"] == "in" else "input")
        return (cid, "inner")

    # splitters: one input, many outputs -> fan out
    split_in: dict[str, tuple] = {}
    split_out: dict[str, list] = {}
    node_ends: dict[str, list] = {}
    pending = []
    for a, op, b in dg.connections:
        if op in ("<=", "<-"):
            a, b = b, a
        ea, eb = endpoint(a, "src"), endpoint(b, "dst")
        if ea is None or eb is None:
            rep.warnings.append(f"skipped connection {a} {op} {b}")
            continue
        if ea[0] == "special" or eb[0] == "special":
            if ea[0] == "special" and special[ea[1]] == "splitter":
                split_out.setdefault(ea[1], []).append(eb)
            if eb[0] == "special" and special[eb[1]] == "splitter":
                split_in[eb[1]] = ea
            for x, y in ((ea, eb), (eb, ea)):
                if x[0] == "special" and special[x[1]] == "node" and y[0] != "special":
                    node_ends.setdefault(x[1], []).append(y)
            continue   # signal monitors are dropped (every variable can be plotted)
        pending.append((ea, eb))
    def root(name, seen=()):
        src = split_in.get(name)
        if src is not None and src[0] == "special" and special.get(src[1]) == "splitter" and src[1] not in seen:
            return root(src[1], seen + (name,))
        return src

    for name in split_out:
        src = root(name)
        if src is None or src[0] == "special":
            continue
        for dst in split_out[name]:
            if dst[0] != "special":
                pending.append((src, dst))
    for ends in node_ends.values():
        pending += [(ends[0], e) for e in ends[1:]]
    for ea, eb in pending:
        try:
            mdl.connect(out, ea, eb)
        except mdl.ModelError as err:
            ca, cb = out.components.get(ea[0]), out.components.get(eb[0])
            rep.warnings.append(f"connection {ca.name if ca else '?'}.{ea[1]} - "
                                f"{cb.name if cb else '?'}.{eb[1]}: {err}")
    return out


def _sidops_comp(el: Elem) -> mdl.Component:
    c = mdl.Component("Sidops", el.name, el.pos, {"type": el.type_name, "ports": el.ports,
                                                  "code": el.code.strip() + "\n"})
    return c


def _convert_elem(el: Elem, rep: ImportReport):
    if len(el.specs) == 1:
        # 'specifications' with a single implementation: just that implementation
        spec = el.specs[0][1]
        el = Elem(el.name, el.pos, spec.kind, spec.type_name, spec.ports, spec.impl_kind,
                  spec.code, spec.diagram, [], "", spec.library)
    t = el.type_name
    if el.kind == "knot" or t in ("OneJunction", "ZeroJunction", "Splitter"):
        if t == "OneJunction":
            _count(rep, "junctions")
            return mdl.Component("One", el.name, el.pos, {})
        if t == "ZeroJunction":
            _count(rep, "junctions")
            return mdl.Component("Zero", el.name, el.pos, {})
        if "Splitter" in t or "split" in t.lower():
            return "splitter"
        if t == "PlusMinus":
            return "plusminus"
        if re.search(r"\b(electric|rotation|translation)\s+knot\b", el.ports or ""):
            return "node"          # an iconic node: every terminal on it is joined
        rep.warnings.append(f"{el.name}: unsupported knot '{t}'")
        return None
    if t == "SignalMonitor":
        return "monitor"
    if el.specs and len(el.specs) > 1 or (t == "Submodel" and el.specs):
        return _as_submodel(el, rep)
    if el.impl_kind == "bg" or t == "Submodel":
        return _as_submodel(el, rep)
    if el.impl_kind == "eq":
        _count(rep, "equation models")
        return _sidops_comp(el)
    rep.warnings.append(f"{el.name}: no implementation found")
    return None


def _as_submodel(el: Elem, rep: ImportReport) -> mdl.Component:
    _count(rep, "submodels")
    sub = mdl.Component(mdl.SUBMODEL, el.name, el.pos, {})
    sub.implementations = {}
    specs = el.specs or [("default", el)]
    for sname, spec in specs:
        decls = sidops.parse_port_decls(spec.ports or el.ports)
        if spec.impl_kind == "bg" and spec.diagram is not None:
            dg = _build_diagram(spec.diagram, decls, rep)
        else:
            # library element with several specifications: one Sidops part + interface ports
            inner = Diag(elems=[Elem(el.name, (300.0, 200.0), spec.kind, spec.type_name, spec.ports,
                                     "eq", spec.code)])
            y = 100.0
            for d in decls:
                names = [d["name"] + "_high", d["name"] + "_low"] if d.get("delta") else [d["name"]]
                for n in names:
                    inner.plugs[n] = (100.0 if d.get("dir") == "in" else 500.0, y)
                    y += 60
                    if d["kind"] == "signal":
                        inner.connections.append((n, "->", f"{el.name}\\{n}") if d["dir"] == "in"
                                                 else (f"{el.name}\\{n}", "->", n))
                    else:
                        inner.connections.append((n, "=>", f"{el.name}\\{n}"))
            dg = _build_diagram(inner, decls, rep)
        name = sname or "default"
        sub.implementations[name] = dg
    sub.active = el.active if el.active in sub.implementations else next(iter(sub.implementations))
    return sub


def _collect_globals(diagram: mdl.Diagram, rep: ImportReport, found: dict | None = None) -> list:
    """'real global K = 3;' in any equation model declares K for the whole model
    (other models use it with 'real global K;'): make those project globals."""
    found = {} if found is None else found
    for c in diagram.components.values():
        if c.is_submodel:
            for impl in (c.implementations or {}).values():
                _collect_globals(impl, rep, found)
            continue
        if c.type != "Sidops":
            continue
        for name, value, unit in sidops.global_parameters(c.params.get("code", "")):
            if name not in found:
                found[name] = {"name": name, "value": value, "unit": unit,
                               "desc": f"global parameter (declared in {c.name})"}
            elif found[name]["value"] != value:
                rep.warnings.append(f"global parameter {name} is declared twice with different values "
                                    f"({found[name]['value']} and {value}); using {found[name]['value']}")
    return list(found.values())


def import_emx(path: str) -> tuple[mdl.Project, ImportReport]:
    text, xml = read_text(path)
    dg = parse_emx(text)
    rep = ImportReport()
    proj = mdl.Project()
    proj.main = _build_diagram(dg, [], rep)
    proj.globals = _collect_globals(proj.main, rep)
    # run settings
    st = {}
    m = re.search(r"<StartTime>([^<]+)</StartTime>", xml)
    if m:
        st["t_start"] = float(m.group(1))
    m = re.search(r"<FinishTime>([^<]+)</FinishTime>", xml)
    if m:
        st["t_end"] = float(m.group(1))
    proj.settings = st
    proj.description = f"Imported from {os.path.basename(path)}"
    return proj, rep
