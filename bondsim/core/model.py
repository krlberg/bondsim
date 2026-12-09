"""Project data model: diagrams, components, connections and submodels.

A :class:`Project` holds a main :class:`Diagram`.  A diagram contains
:class:`Component` instances and :class:`Connection` s between their ports.
A component of type ``"Submodel"`` owns several *implementations* (each a
diagram) of which one is active, just like 20-sim.  The interface of a
submodel is formed by the interface-port components (``SignalInPort`` …) in
its active implementation.

Everything is plain data so it serialises to JSON (``.bsim`` files).
"""
from __future__ import annotations

import copy
import json
import os
import re
import uuid
from dataclasses import dataclass, field

from . import library as lib
from .library import PortDef

FORMAT = "bondsim-model/1"
SUBMODEL = lib.SUBMODEL


def new_id() -> str:
    return uuid.uuid4().hex[:10]


@dataclass
class Connection:
    src: tuple[str, str]           # (component id, port name)
    dst: tuple[str, str]
    id: str = field(default_factory=new_id)
    points: list = field(default_factory=list)   # optional bend points [[x, y], ...]

    def to_json(self):
        return {"id": self.id, "src": list(self.src), "dst": list(self.dst), "points": self.points}

    @staticmethod
    def from_json(d):
        return Connection(tuple(d["src"]), tuple(d["dst"]), d.get("id") or new_id(), d.get("points", []))

    def other(self, comp_id: str):
        return self.dst if self.src[0] == comp_id else self.src


@dataclass
class Component:
    type: str
    name: str
    pos: tuple[float, float] = (0.0, 0.0)
    params: dict = field(default_factory=dict)
    id: str = field(default_factory=new_id)
    rotation: int = 0              # degrees, multiple of 90
    flip: bool = False
    # submodel only
    implementations: dict | None = None     # name -> Diagram
    active: str | None = None
    param_meta: dict = field(default_factory=dict)   # submodel parameter units/descriptions
    port_sides: dict = field(default_factory=dict)   # submodel port -> side override
    note: str = ""

    @property
    def is_submodel(self) -> bool:
        return self.type == SUBMODEL

    def active_diagram(self) -> "Diagram":
        assert self.implementations is not None
        return self.implementations[self.active]

    def to_json(self):
        d = {"id": self.id, "type": self.type, "name": self.name, "pos": list(self.pos),
             "params": dict(self.params), "rotation": self.rotation, "flip": self.flip}
        if self.note:
            d["note"] = self.note
        if self.is_submodel:
            d["implementations"] = {k: v.to_json() for k, v in self.implementations.items()}
            d["active"] = self.active
            d["param_meta"] = self.param_meta
            d["port_sides"] = self.port_sides
        return d

    @staticmethod
    def from_json(d):
        c = Component(d["type"], d["name"], tuple(d.get("pos", (0, 0))), dict(d.get("params", {})),
                      d.get("id") or new_id(), int(d.get("rotation", 0)), bool(d.get("flip", False)))
        c.note = d.get("note", "")
        if c.type == SUBMODEL:
            c.implementations = {k: Diagram.from_json(v) for k, v in d.get("implementations", {}).items()}
            if not c.implementations:
                c.implementations = {"default": Diagram()}
            c.active = d.get("active") or next(iter(c.implementations))
            c.param_meta = d.get("param_meta", {})
            c.port_sides = d.get("port_sides", {})
        return c


@dataclass
class Annotation:
    text: str
    pos: tuple[float, float] = (0.0, 0.0)
    id: str = field(default_factory=new_id)
    size: float = 10.0
    color: str = "#444444"

    def to_json(self):
        return {"id": self.id, "text": self.text, "pos": list(self.pos), "size": self.size, "color": self.color}

    @staticmethod
    def from_json(d):
        return Annotation(d.get("text", ""), tuple(d.get("pos", (0, 0))), d.get("id") or new_id(),
                          d.get("size", 10.0), d.get("color", "#444444"))


@dataclass
class Diagram:
    components: dict = field(default_factory=dict)     # id -> Component
    connections: list = field(default_factory=list)    # [Connection]
    annotations: list = field(default_factory=list)    # [Annotation]

    def to_json(self):
        return {"components": [c.to_json() for c in self.components.values()],
                "connections": [c.to_json() for c in self.connections],
                "annotations": [a.to_json() for a in self.annotations]}

    @staticmethod
    def from_json(d):
        dg = Diagram()
        for cd in d.get("components", []):
            c = Component.from_json(cd)
            dg.components[c.id] = c
        dg.connections = [Connection.from_json(x) for x in d.get("connections", [])]
        dg.annotations = [Annotation.from_json(x) for x in d.get("annotations", [])]
        return dg

    # -- lookup ---------------------------------------------------------------
    def by_name(self, name: str) -> Component | None:
        for c in self.components.values():
            if c.name == name:
                return c
        return None

    def connections_of(self, comp_id: str, port: str | None = None) -> list[Connection]:
        out = []
        for cn in self.connections:
            for end in (cn.src, cn.dst):
                if end[0] == comp_id and (port is None or end[1] == port):
                    out.append(cn)
                    break
        return out

    def unique_name(self, base: str) -> str:
        base = re.sub(r"\W", "_", base) or "C"
        if base[0].isdigit():
            base = "_" + base
        names = {c.name for c in self.components.values()}
        if base not in names:
            return base
        stem = base.rstrip("0123456789") or base
        i = 1
        while f"{stem}{i}" in names:
            i += 1
        return f"{stem}{i}"


@dataclass
class Project:
    main: Diagram = field(default_factory=Diagram)
    settings: dict = field(default_factory=dict)
    globals: list = field(default_factory=list)     # [{"name","value","unit","desc"}]
    plots: list = field(default_factory=list)       # plot setups, owned by the GUI
    animation: dict = field(default_factory=dict)
    description: str = ""
    path: str | None = None

    def to_json(self):
        return {"format": FORMAT, "description": self.description, "settings": self.settings,
                "globals": self.globals, "plots": self.plots, "animation": self.animation,
                "main": self.main.to_json()}

    @staticmethod
    def from_json(d, path=None):
        if d.get("format", FORMAT).split("/")[0] != FORMAT.split("/")[0]:
            raise ValueError("not a Bondsim model file")
        p = Project(Diagram.from_json(d.get("main", {})), clean_settings(d.get("settings", {})),
                    list(d.get("globals", [])), list(d.get("plots", [])), dict(d.get("animation", {})),
                    d.get("description", ""), path)
        return p

    def save(self, path: str | None = None):
        path = path or self.path
        if not path:
            raise ValueError("no file name")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_json(), fh, indent=1)
        os.replace(tmp, path)
        self.path = path

    @staticmethod
    def load(path: str) -> "Project":
        with open(path, encoding="utf-8") as fh:
            return Project.from_json(json.load(fh), path)

    def copy(self) -> "Project":
        return Project.from_json(copy.deepcopy(self.to_json()), self.path)


DEFAULT_SETTINGS = {
    "t_start": 0.0,
    "t_end": 10.0,
    "method": "rk45",        # euler | rk4 | rk23 | rk45 | bdf | radau | lsoda
    "step": 1e-3,            # fixed step size (euler, rk4)
    "max_step": 0.01,        # adaptive methods
    "rtol": 1e-6,
    "atol": 1e-8,
    "output_points": 2001,   # number of stored points
    "discrete_ts": 0.0005,   # global sample time for discrete blocks (2000 Hz)
}


def clean_settings(settings: dict | None) -> dict:
    """Run settings with every known value of the right type; a value that is not a
    number (e.g. from a hand-edited file) falls back to its default."""
    out = dict(settings or {})
    for key, default in DEFAULT_SETTINGS.items():
        if key not in out:
            continue
        v = out[key]
        try:
            if isinstance(default, str):
                v = str(v)
            elif key == "output_points":
                v = max(2, int(float(v)))
            else:
                v = float(v)
                if v != v or v in (float("inf"), float("-inf")):
                    raise ValueError
        except (TypeError, ValueError):
            v = default
        out[key] = v
    return out


def settings_of(project: Project) -> dict:
    s = dict(DEFAULT_SETTINGS)
    s.update(clean_settings(project.settings))
    return s


# ----------------------------------------------------------------------------
# ports


def submodel_ports(comp: Component) -> list[PortDef]:
    """Ports of a submodel, read from the interface components inside it."""
    ports = []
    dg = comp.active_diagram()
    for c in sorted(dg.components.values(), key=lambda c: (c.pos[1], c.pos[0])):
        t = c.type
        side = comp.port_sides.get(c.name)
        if t == "SignalInPort":
            ports.append(PortDef(c.name, "in", side=side or "left"))
        elif t == "SignalOutPort":
            ports.append(PortDef(c.name, "out", side=side or "right"))
        elif t == "BondPort":
            ports.append(PortDef(c.name, "bond", side=side or "left"))
        elif t.endswith("Port") and t in lib.INTERFACE_TYPES:
            dom = t[:-4].lower()
            ports.append(PortDef(c.name, "term", domain=dom, side=side or "left"))
    return ports


def port_defs(comp: Component) -> list[PortDef]:
    if comp.is_submodel:
        return submodel_ports(comp)
    return lib.get(comp.type).port_defs(comp.params)


def port_def(comp: Component, port: str) -> PortDef | None:
    for p in port_defs(comp):
        if p.name == port:
            return p
    return None


# ----------------------------------------------------------------------------
# editing helpers (used by the GUI and tests)


class ModelError(ValueError):
    pass


def new_component(diagram: Diagram, type_key: str, pos=(0.0, 0.0), name: str | None = None) -> Component:
    if type_key == SUBMODEL:
        comp = Component(SUBMODEL, diagram.unique_name(name or "Submodel"), tuple(pos))
        comp.implementations = {"default": Diagram()}
        comp.active = "default"
    else:
        ct = lib.get(type_key)
        base = name or _default_name(ct)
        comp = Component(type_key, diagram.unique_name(base), tuple(pos), ct.default_params())
    diagram.components[comp.id] = comp
    return comp


def _default_name(ct) -> str:
    special = {"Zero": "Zero", "One": "One", "SignalInPort": "input", "SignalOutPort": "output",
               "BondPort": "p", "ElectricPort": "p", "RotationPort": "flange",
               "TranslationPort": "flange"}
    if ct.key in special:
        return special[ct.key]
    return ct.key


def rename(diagram: Diagram, comp: Component, new: str):
    new = new.strip()
    if not re.fullmatch(r"[A-Za-z_]\w*", new):
        raise ModelError("a name must start with a letter and contain only letters, digits and _")
    other = diagram.by_name(new)
    if other is not None and other is not comp:
        raise ModelError(f"there is already a component called '{new}'")
    comp.name = new


def remove_components(diagram: Diagram, ids):
    ids = set(ids)
    for i in ids:
        diagram.components.pop(i, None)
    diagram.connections = [c for c in diagram.connections if c.src[0] not in ids and c.dst[0] not in ids]


def can_connect(diagram: Diagram, a: tuple[str, str], b: tuple[str, str]) -> tuple[bool, str, bool]:
    """Check a connection between ports a and b.

    Returns (ok, message, swap) where swap means the connection must be stored
    as b -> a (signal connections always go from an output to an input).
    """
    if a[0] == b[0]:
        return False, "cannot connect a component to itself", False
    ca, cb = diagram.components.get(a[0]), diagram.components.get(b[0])
    if ca is None or cb is None:
        return False, "unknown component", False
    pa, pb = port_def(ca, a[1]), port_def(cb, b[1])
    if pa is None or pb is None:
        return False, "unknown port", False
    ka, kb = pa.kind, pb.kind
    sig = {"in", "out"}
    if ka in sig or kb in sig:
        if {ka, kb} != sig:
            return False, "a signal must go from an output to an input", False
        swap = ka == "in"
        dst = a if swap else b
        if diagram.connections_of(dst[0], dst[1]):
            return False, "this input is already connected", False
        return True, "", swap
    power = {"bond", "junction"}
    if ka in power or kb in power:
        if ka not in power or kb not in power:
            return False, "a bond can only connect bond-graph ports", False
        for end, kind in ((a, ka), (b, kb)):
            if kind == "bond" and diagram.connections_of(end[0], end[1]):
                return False, f"port '{end[1]}' already has a bond", False
        return True, "", False
    if ka == "term" and kb == "term":
        if pa.domain != pb.domain:
            return False, f"cannot connect {pa.domain} to {pb.domain}", False
        for cn in diagram.connections:
            if {tuple(cn.src), tuple(cn.dst)} == {tuple(a), tuple(b)}:
                return False, "already connected", False
        return True, "", False
    return False, "these ports cannot be connected", False


def connect(diagram: Diagram, a: tuple[str, str], b: tuple[str, str], points=None) -> Connection:
    ok, msg, swap = can_connect(diagram, a, b)
    if not ok:
        raise ModelError(msg)
    if swap:
        a, b = b, a
    cn = Connection(tuple(a), tuple(b), points=list(points or []))
    diagram.connections.append(cn)
    return cn


def connection_kind(diagram: Diagram, cn: Connection) -> str:
    """'signal' | 'bond' | 'term'."""
    p = port_def(diagram.components[cn.src[0]], cn.src[1])
    if p is None:
        return "signal"
    if p.kind in ("in", "out"):
        return "signal"
    if p.kind in ("bond", "junction"):
        return "bond"
    return "term"


def add_implementation(comp: Component, name: str, copy_from: str | None = None) -> Diagram:
    if not comp.is_submodel:
        raise ModelError("only submodels have implementations")
    name = name.strip()
    if not name:
        raise ModelError("empty implementation name")
    if name in comp.implementations:
        raise ModelError(f"implementation '{name}' already exists")
    src = comp.implementations.get(copy_from or comp.active)
    dg = Diagram.from_json(copy.deepcopy(src.to_json())) if src is not None else Diagram()
    _fresh_ids(dg)
    comp.implementations[name] = dg
    return dg


def _fresh_ids(dg: Diagram):
    remap = {}
    new_comps = {}
    for old, c in dg.components.items():
        c.id = new_id()
        remap[old] = c.id
        new_comps[c.id] = c
        if c.is_submodel:
            for sub in c.implementations.values():
                _fresh_ids(sub)
    dg.components = new_comps
    for cn in dg.connections:
        cn.id = new_id()
        cn.src = (remap.get(cn.src[0], cn.src[0]), cn.src[1])
        cn.dst = (remap.get(cn.dst[0], cn.dst[0]), cn.dst[1])


def copy_components(diagram: Diagram, ids) -> dict:
    """Clipboard payload for the given components and the connections between them."""
    ids = set(ids)
    comps = [diagram.components[i].to_json() for i in ids if i in diagram.components]
    conns = [c.to_json() for c in diagram.connections if c.src[0] in ids and c.dst[0] in ids]
    return {"components": comps, "connections": conns}


def paste_components(diagram: Diagram, payload: dict, offset=(30, 30)) -> list[str]:
    tmp = Diagram.from_json(copy.deepcopy(payload))
    _fresh_ids(tmp)
    new_ids = []
    for c in tmp.components.values():
        c.name = diagram.unique_name(c.name)
        c.pos = (c.pos[0] + offset[0], c.pos[1] + offset[1])
        diagram.components[c.id] = c
        new_ids.append(c.id)
    diagram.connections.extend(tmp.connections)
    return new_ids


_PORT_TYPE = {"in": "SignalInPort", "out": "SignalOutPort", "bond": "BondPort", "junction": "BondPort"}


def implode(diagram: Diagram, ids, name: str = "Submodel") -> Component:
    """Group the given components into a new submodel (20-sim 'implode')."""
    ids = set(ids)
    if not ids:
        raise ModelError("nothing selected")
    comps = [diagram.components[i] for i in ids]
    cx = sum(c.pos[0] for c in comps) / len(comps)
    cy = sum(c.pos[1] for c in comps) / len(comps)
    sub = Component(SUBMODEL, diagram.unique_name(name), (cx, cy))
    inner = Diagram()
    sub.implementations = {"default": inner}
    sub.active = "default"
    for c in comps:
        inner.components[c.id] = c
        del diagram.components[c.id]
    xs = [c.pos[0] for c in comps]
    left, right = min(xs) - 90, max(xs) + 90
    keep = []
    shared = {}     # one signal port for an output that fans out over the group boundary
    for cn in diagram.connections:
        a_in, b_in = cn.src[0] in ids, cn.dst[0] in ids
        if a_in and b_in:
            inner.connections.append(cn)
            continue
        if not a_in and not b_in:
            keep.append(cn)
            continue
        inside, outside = (cn.src, cn.dst) if a_in else (cn.dst, cn.src)
        pd = port_def(inner.components[inside[0]], inside[1])
        if pd.kind == "out" and ("out", tuple(inside)) in shared:
            keep.append(Connection((sub.id, shared[("out", tuple(inside))]), outside, cn.id, cn.points))
            continue
        if pd.kind == "in" and ("in", tuple(outside)) in shared:
            pc_id = next(c.id for c in inner.components.values()
                         if c.name == shared[("in", tuple(outside))])
            inner.connections.append(Connection((pc_id, "output"), inside))
            continue
        if pd.kind == "term":
            ptype = f"{pd.domain.capitalize()}Port"
        else:
            ptype = _PORT_TYPE[pd.kind]
        y = inner.components[inside[0]].pos[1]
        x = left if (pd.kind == "in" or (pd.kind not in ("out",) and a_in is False)) else right
        if pd.kind == "out":
            x = right
        pname = inner.unique_name(f"{inside[1]}_{inner.components[inside[0]].name}"
                                  if pd.kind != "junction" else "p")
        pc = Component(ptype, pname, (x, y), {})
        inner.components[pc.id] = pc
        if pd.kind == "in":          # outside output -> inner input
            inner.connections.append(Connection((pc.id, "output"), inside))
            keep.append(Connection(outside, (sub.id, pname), cn.id, cn.points))
            shared[("in", tuple(outside))] = pname
        elif pd.kind == "out":
            inner.connections.append(Connection(inside, (pc.id, "input")))
            keep.append(Connection((sub.id, pname), outside, cn.id, cn.points))
            shared[("out", tuple(inside))] = pname
        elif pd.kind in ("bond", "junction"):
            if a_in:   # bond leaves the group
                inner.connections.append(Connection(inside, (pc.id, "inner")))
                keep.append(Connection((sub.id, pname), outside, cn.id, cn.points))
            else:
                inner.connections.append(Connection((pc.id, "inner"), inside))
                keep.append(Connection(outside, (sub.id, pname), cn.id, cn.points))
        else:
            inner.connections.append(Connection((pc.id, "inner"), inside))
            keep.append(Connection(outside, (sub.id, pname), cn.id, cn.points))
    diagram.connections = keep
    diagram.components[sub.id] = sub
    return sub


def explode(diagram: Diagram, sub_id: str) -> list[str]:
    """Undo implode: put the active implementation back into the parent diagram."""
    sub = diagram.components[sub_id]
    if not sub.is_submodel:
        raise ModelError("not a submodel")
    inner = Diagram.from_json(copy.deepcopy(sub.active_diagram().to_json()))
    _fresh_ids(inner)
    if sub.params:
        raise ModelError("this submodel has parameters; remove them before exploding")
    ports = {c.name: c for c in inner.components.values() if c.type in lib.INTERFACE_TYPES}
    port_ids = {c.id for c in ports.values()}
    dx = sub.pos[0] - (sum(c.pos[0] for c in inner.components.values()) / max(1, len(inner.components)))
    dy = sub.pos[1] - (sum(c.pos[1] for c in inner.components.values()) / max(1, len(inner.components)))
    new_ids = []
    for c in inner.components.values():
        if c.id in port_ids:
            continue
        c.name = diagram.unique_name(c.name)
        c.pos = (c.pos[0] + dx, c.pos[1] + dy)
        diagram.components[c.id] = c
        new_ids.append(c.id)
    # inner connections not touching ports
    for cn in inner.connections:
        if cn.src[0] not in port_ids and cn.dst[0] not in port_ids:
            diagram.connections.append(cn)
    # reconnect through ports
    outer = [cn for cn in diagram.connections if sub_id in (cn.src[0], cn.dst[0])]
    diagram.connections = [cn for cn in diagram.connections if cn not in outer]
    for cn in outer:
        sub_end = cn.src if cn.src[0] == sub_id else cn.dst
        other = cn.dst if cn.src[0] == sub_id else cn.src
        pc = ports.get(sub_end[1])
        if pc is None:
            continue
        for icn in inner.connections:
            if pc.id in (icn.src[0], icn.dst[0]):
                inner_end = icn.dst if icn.src[0] == pc.id else icn.src
                if inner_end[0] in port_ids:
                    continue              # port wired straight to another port: below
                if cn.src[0] == sub_id:   # sub -> other
                    diagram.connections.append(Connection(inner_end, other, points=cn.points))
                else:
                    diagram.connections.append(Connection(other, inner_end, points=cn.points))
    # ports wired directly to each other inside: connect the outside ends to each other
    by_id = {c.id: c for c in ports.values()}

    def outer_at(port_name):
        return [cn for cn in outer if (cn.src if cn.src[0] == sub_id else cn.dst)[1] == port_name]
    for icn in inner.connections:
        if icn.src[0] in port_ids and icn.dst[0] in port_ids:
            for ca in outer_at(by_id[icn.src[0]].name):
                for cb in outer_at(by_id[icn.dst[0]].name):
                    oa = ca.dst if ca.src[0] == sub_id else ca.src
                    ob = cb.dst if cb.src[0] == sub_id else cb.src
                    if ca.src[0] == sub_id and cb.dst[0] == sub_id:
                        diagram.connections.append(Connection(ob, oa))
                    else:
                        diagram.connections.append(Connection(oa, ob))
    del diagram.components[sub_id]
    return new_ids


def walk(diagram: Diagram, prefix: str = ""):
    """Yield (path, component, diagram) for all components, active implementations only."""
    for c in diagram.components.values():
        path = prefix + c.name
        yield path, c, diagram
        if c.is_submodel:
            yield from walk(c.active_diagram(), path + ".")


def find_path(project: Project, path: str):
    """Locate component by dotted path in active implementations."""
    for p, c, dg in walk(project.main):
        if p == path:
            return c, dg
    return None, None


_CODE_SECTIONS = ("parameters", "constants", "variables", "initialequations", "initialvalues", "states",
                  "equations", "code", "interface", "implementation")
_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


def set_code_parameter(code: str, name: str, value: str) -> str | None:
    """Rewrite ``name = <value>`` in the parameters section of equation code (SIDOPS or the
    equation block). Only plain numbers are written into code; returns None when the
    declaration is not found or the value is not a number."""
    if not _NUMBER.fullmatch(value.strip()):
        return None
    lines = code.split("\n")
    sec = None
    decl = re.compile(r"^(\s*(?:real\s+|integer\s+)?(?:(?:global|hidden)\s+)*" + re.escape(name)
                      + r"\s*=\s*)([^;{\n/]*?)(\s*(?:\{[^}]*\})?\s*;?\s*(?://.*|#.*)?)$")
    for i, ln in enumerate(lines):
        word = ln.strip().rstrip(":").lower()
        if word in _CODE_SECTIONS:
            sec = word
            continue
        if sec != "parameters":
            continue
        m = decl.match(ln)
        if m and m.group(2).strip():
            lines[i] = m.group(1) + value.strip() + m.group(3)
            return "\n".join(lines)
    return None
