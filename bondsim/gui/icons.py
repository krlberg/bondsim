"""Drawing of components: geometry (size, port positions) and painting.

Everything is computed in a *canonical* frame (unrotated, not flipped, centred
on (0, 0)) and then mapped with the component's transform (flip, then
rotation).  Text is always drawn upright.

Public API
----------
``Geometry(comp)``            size, port positions/sides and outline of a component
``paint_component(p, g, ...)`` draw the body and the port markers
``type_pixmap(key, size)``    small preview of a library type (library panel)
"""
from __future__ import annotations

import math
import re

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen,
                           QPixmap, QPolygonF, QTransform)

from ..core import library as lib
from ..core import model as mdl

# ----------------------------------------------------------------------------
# palette

INK = QColor("#262626")
MUTED = QColor("#6b6b6b")
FILL = QColor("#ffffff")
BLOCK_FILL = QColor("#f3f6fb")
BLOCK_EDGE = QColor("#3a4a63")
SUB_FILL = QColor("#eef4ea")
SUB_EDGE = QColor("#4d6b3c")
SIGNAL = QColor("#1d4e89")
BOND = QColor("#8b1a1a")
SELECT = QColor("#2f80ed")
ERROR = QColor("#d0021b")
DOMAIN = {"electric": QColor("#1f63c6"), "rotation": QColor("#24913a"),
          "translation": QColor("#e07400"), None: QColor("#777777")}

SIDE_VEC = {"left": (-1, 0), "right": (1, 0), "top": (0, -1), "bottom": (0, 1)}
VEC_SIDE = {v: k for k, v in SIDE_VEC.items()}

def font(px: float, bold=False, italic=False, family: str | None = None) -> QFont:
    f = QFont(family) if family else QFont()
    f.setPixelSize(max(1, int(round(px))))
    f.setBold(bold)
    f.setItalic(italic)
    return f


def text_width(text: str, f: QFont) -> float:
    return QFontMetricsF(f).horizontalAdvance(text)


def port_color(pd) -> QColor:
    if pd.kind in ("in", "out"):
        return SIGNAL
    if pd.kind in ("bond", "junction"):
        return BOND
    return DOMAIN.get(pd.domain, DOMAIN[None])


# ----------------------------------------------------------------------------
# helpers


def comp_icon(comp) -> dict:
    if comp.is_submodel:
        return {"kind": "submodel"}
    try:
        return dict(lib.get(comp.type).icon or {"kind": "block", "text": comp.type})
    except KeyError:
        return {"kind": "block", "text": comp.type}


def visible_ports(comp) -> list:
    """Port definitions shown on the item (the 'outer' side of interface ports is hidden)."""
    try:
        pdefs = mdl.port_defs(comp)
    except Exception:
        return []
    if not comp.is_submodel and comp.type in lib.INTERFACE_TYPES:
        pdefs = [p for p in pdefs if p.name != "outer"]
    return pdefs


_SHORT = {"phi": "φ", "omega": "ω", "x": "x", "v": "v", "F": "F", "T": "T"}


class PortGeom:
    __slots__ = ("pdef", "pos", "side", "canon", "canon_side")

    def __init__(self, pdef, canon: QPointF, canon_side: str):
        self.pdef = pdef
        self.canon = canon
        self.canon_side = canon_side
        self.pos = QPointF(canon)
        self.side = canon_side

    @property
    def name(self):
        return self.pdef.name


class Geometry:
    """Size and port layout of a component."""

    def __init__(self, comp):
        self.comp = comp
        self.icon = comp_icon(comp)
        self.kind = self.icon.get("kind", "block")
        self.text = str(self.icon.get("text", ""))
        self.round = bool(self.icon.get("round"))
        self.pdefs = visible_ports(comp)
        self.T = QTransform()
        self.T.rotate(int(comp.rotation) % 360)
        if comp.flip:
            self.T.scale(-1, 1)
        self.port_labels = False
        self.fraction = None
        self._size()
        self._ports()
        rect = QRectF(-self.w / 2, -self.h / 2, self.w, self.h)
        self.body = self.T.mapRect(rect)
        # connections to text items are clipped at the body outline
        self.clip = None
        if self.kind == "text":
            self.clip = "circle" if self.round else "rect"
        self.radius = self.w / 2

    # -- size -------------------------------------------------------------
    def _side_counts(self):
        cnt = {"left": 0, "right": 0, "top": 0, "bottom": 0}
        for p in self.pdefs:
            cnt[self._canon_side(p)] += 1
        return cnt

    def _canon_side(self, pd):
        if self.comp.is_submodel:
            return pd.side if pd.side in SIDE_VEC else "left"
        return pd.side if pd.side in SIDE_VEC else "left"

    def _size(self):
        k = self.kind
        cnt = self._side_counts()
        nv = max(cnt["left"], cnt["right"])
        nh = max(cnt["top"], cnt["bottom"])
        if k == "text":
            f = font(15, bold=True)
            if self.round:
                self.w = self.h = 24.0
            else:
                self.w = max(22.0, text_width(self.text, f) + 10)
                self.h = 24.0
        elif k == "symbol":
            self.w = self.h = 48.0
            self.w = max(self.w, 16.0 * nh + 8)
            self.h = max(self.h, 16.0 * nv + 8)
        elif k == "triangle":
            self.w, self.h = 42.0, 38.0
        elif k == "round":
            self.w = self.h = 32.0
        elif k == "port":
            f = font(10, bold=True)
            self.w = max(34.0, text_width(self.text, f) + 22)
            self.h = 20.0
        elif k == "submodel":
            comp = self.comp
            name_w = text_width(comp.name, font(12, bold=True))
            impl_w = text_width(comp.active or "", font(9, italic=True))
            lab_l = max([text_width(p.name, font(9)) for p in self.pdefs if self._canon_side(p) == "left"] or [0])
            lab_r = max([text_width(p.name, font(9)) for p in self.pdefs if self._canon_side(p) == "right"] or [0])
            base = max(72.0, max(name_w, impl_w) + 22, 18.0 * nh + 16)
            full = name_w + 2 * max(lab_l, lab_r) + 30
            self.port_labels = full <= max(base, 170.0)
            self.w = max(base, full) if self.port_labels else base
            self.h = max(48.0, 18.0 * nv + 14)
        else:  # block
            if self.comp.type == "Sidops":
                t = str(self.comp.params.get("type", "")).split("-")[-1].split("\\")[-1]
                if 0 < len(t) <= 14:
                    self.text = t
            f = font(13, bold=False)
            tw = text_width(self.text, f)
            ins = [p for p in self.pdefs if self._canon_side(p) == "left"]
            outs = [p for p in self.pdefs if self._canon_side(p) == "right"]
            self.port_labels = len(ins) > 1 or len(outs) > 1
            self.fraction = tf_fraction(self.comp)
            if self.fraction:
                ff = font(11)
                tw = max(text_width(self.fraction[0], ff), text_width(self.fraction[1], ff))
            extra = 0.0
            if self.port_labels:
                lf = font(9)
                extra = (max([text_width(p.name, lf) for p in ins] or [0])
                         + max([text_width(p.name, lf) for p in outs] or [0]) + 8)
            self.w = max(48.0, tw + 18 + extra, 18.0 * nh + 10)
            self.h = max(36.0, 18.0 * nv + 8)
        self.w = float(round(self.w / 2) * 2)
        self.h = float(round(self.h / 2) * 2)

    # -- ports ------------------------------------------------------------
    def _ports(self):
        self.ports: list[PortGeom] = []
        groups: dict[str, list] = {"left": [], "right": [], "top": [], "bottom": []}
        for p in self.pdefs:
            groups[self._canon_side(p)].append(p)
        w, h = self.w, self.h
        if self.kind == "round" and groups["left"] and not (groups["top"] or groups["bottom"]):
            n = len(groups["left"])
            angles = ({1: [180], 2: [180, 90], 3: [180, 90, 270]}[n] if n <= 3
                      else [100 + 160 * i / (n - 1) for i in range(n)])
            r = w / 2
            for pd, ang in zip(groups["left"], angles):
                a = math.radians(ang)
                pt = QPointF(round(r * math.cos(a), 3), round(r * math.sin(a), 3))
                side = "bottom" if 45 < ang < 135 else ("top" if 225 < ang < 315 else "left")
                pg = PortGeom(pd, pt, side)
                self._finish_port(pg)
            groups["left"] = []
        for side, plist in groups.items():
            n = len(plist)
            for i, pd in enumerate(plist):
                if self.kind == "round" or (self.kind == "text" and self.round):
                    r = w / 2
                    base = {"left": 180, "right": 0, "top": 270, "bottom": 90}[side]
                    spread = min(70.0, 28.0 * (n - 1))
                    ang = base + (-spread + 2 * spread * i / (n - 1) if n > 1 else 0)
                    a = math.radians(ang)
                    pt = QPointF(r * math.cos(a), r * math.sin(a))
                elif side in ("left", "right"):
                    x = -w / 2 if side == "left" else w / 2
                    y = -h / 2 + h * (i + 1) / (n + 1)
                    if self.kind == "triangle" and side == "right":
                        y = 0.0
                    pt = QPointF(x, round(y))
                else:
                    y = -h / 2 if side == "top" else h / 2
                    x = -w / 2 + w * (i + 1) / (n + 1)
                    pt = QPointF(round(x), y)
                self._finish_port(PortGeom(pd, pt, side))

    def _finish_port(self, pg: PortGeom):
        pg.pos = self.T.map(pg.canon)
        v = self.T.map(QPointF(*SIDE_VEC[pg.canon_side])) - self.T.map(QPointF(0, 0))
        pg.side = VEC_SIDE.get((int(round(v.x())), int(round(v.y()))), pg.canon_side)
        self.ports.append(pg)

    def port(self, name) -> PortGeom | None:
        for p in self.ports:
            if p.pdef.name == name:
                return p
        return None

    def outline_point(self, toward: QPointF) -> QPointF:
        """Point on the (clipped) outline in the direction of ``toward`` (item coordinates)."""
        dx, dy = toward.x(), toward.y()
        d = math.hypot(dx, dy)
        if d < 1e-6:
            return QPointF(0, 0)
        if self.clip == "circle":
            r = self.radius + 2
            return QPointF(dx / d * r, dy / d * r)
        hw, hh = self.body.width() / 2 + 2, self.body.height() / 2 + 2
        s = min(hw / abs(dx) if abs(dx) > 1e-9 else 1e9, hh / abs(dy) if abs(dy) > 1e-9 else 1e9)
        return QPointF(dx * s, dy * s)


# ----------------------------------------------------------------------------
# painting


class _Ctx:
    """Painter wrapper: shapes in the canonical frame, text upright."""

    def __init__(self, p: QPainter, g: Geometry):
        self.p = p
        self.g = g
        self.base = p.worldTransform()
        self.canon = g.T * self.base

    def enter(self):
        self.p.setWorldTransform(self.canon)

    def leave(self):
        self.p.setWorldTransform(self.base)

    def text(self, pt: QPointF, text: str, f: QFont, color=INK, align=Qt.AlignCenter, w=200, h=40):
        """Draw upright text centred on canonical point pt."""
        c = self.g.T.map(pt)
        self.p.save()
        self.p.setWorldTransform(self.base)
        self.p.setFont(f)
        self.p.setPen(color)
        r = QRectF(c.x() - w / 2, c.y() - h / 2, w, h)
        if align & Qt.AlignLeft:
            r = QRectF(c.x(), c.y() - h / 2, w, h)
        elif align & Qt.AlignRight:
            r = QRectF(c.x() - w, c.y() - h / 2, w, h)
        self.p.drawText(r, align | Qt.AlignVCenter, text)
        self.p.restore()


def _pen(color, width=1.4, style=Qt.SolidLine):
    pen = QPen(color, width, style)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    return pen


def paint_component(p: QPainter, g: Geometry, selected=False, hover=False, connected=frozenset(),
                    show_ports=None, error=False):
    """Paint body + port markers in item coordinates."""
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)
    c = _Ctx(p, g)
    k = g.kind
    if selected or hover:
        hl = QColor(SELECT)
        hl.setAlpha(45 if selected else 22)
        p.setPen(Qt.NoPen)
        p.setBrush(hl)
        r = g.body.adjusted(-4, -4, 4, 4)
        if k in ("round",) or (k == "text" and g.round):
            p.drawEllipse(r)
        else:
            p.drawRoundedRect(r, 5, 5)
    if k == "text":
        _paint_text(c, g, hover or selected)
    elif k == "symbol":
        _paint_symbol(c, g, connected)
    elif k == "triangle":
        _paint_triangle(c, g)
    elif k == "round":
        _paint_round(c, g)
    elif k == "port":
        _paint_port(c, g)
    elif k == "submodel":
        _paint_submodel(c, g)
    else:
        _paint_block(c, g)
    if error:
        p.setPen(_pen(ERROR, 1.6, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(g.body.adjusted(-6, -6, 6, 6), 6, 6)
    if k == "submodel" and hover and not g.port_labels:
        _paint_outer_port_labels(c, g)
    if show_ports is None:
        show_ports = k != "text" or hover
    if show_ports:
        for pg in g.ports:
            _paint_port_marker(p, g, pg, pg.pdef.name in connected, hover)
    p.restore()


def _paint_outer_port_labels(c: _Ctx, g: Geometry):
    """Port names outside the item (hover only, for compact submodels)."""
    p = c.p
    lf = font(10)
    for pg in g.ports:
        pos, side = pg.pos, pg.side
        tw = text_width(pg.pdef.name, lf) + 8
        if side == "left":
            r = QRectF(pos.x() - tw - 6, pos.y() - 7, tw, 14)
        elif side == "right":
            r = QRectF(pos.x() + 6, pos.y() - 7, tw, 14)
        elif side == "top":
            r = QRectF(pos.x() - tw / 2, pos.y() - 22, tw, 14)
        else:
            r = QRectF(pos.x() - tw / 2, pos.y() + 8, tw, 14)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 225))
        p.drawRoundedRect(r, 3, 3)
        p.setFont(lf)
        p.setPen(MUTED)
        p.drawText(r, Qt.AlignCenter, pg.pdef.name)


def _paint_port_marker(p: QPainter, g: Geometry, pg: PortGeom, connected: bool, hover: bool):
    pd = pg.pdef
    pos = pg.pos
    vx, vy = SIDE_VEC[pg.side]
    col = port_color(pd)
    p.save()
    if pd.kind in ("in", "out"):
        if connected and not hover:
            p.restore()
            return
        # small triangle outside the body, pointing in the signal direction
        if pd.kind == "in":
            tip = QPointF(pos.x(), pos.y())
            base = QPointF(pos.x() + vx * 7, pos.y() + vy * 7)
        else:
            tip = QPointF(pos.x() + vx * 7, pos.y() + vy * 7)
            base = QPointF(pos.x(), pos.y())
        nx, ny = -vy, vx
        poly = QPolygonF([tip, QPointF(base.x() + nx * 3.5, base.y() + ny * 3.5),
                          QPointF(base.x() - nx * 3.5, base.y() - ny * 3.5)])
        p.setPen(_pen(col, 1.1))
        p.setBrush(Qt.NoBrush if pd.optional else QBrush(col))
        p.drawPolygon(poly)
    elif pd.kind == "term":
        p.setPen(_pen(col, 1.2))
        p.setBrush(Qt.white if (pd.optional and not connected) else QBrush(col))
        p.drawRect(QRectF(pos.x() - 3.2, pos.y() - 3.2, 6.4, 6.4))
    elif pd.kind == "junction":
        if hover:
            pen = _pen(BOND, 1.0, Qt.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            r = g.radius + 4
            p.drawEllipse(QPointF(0, 0), r, r)
    else:  # bond
        if g.kind == "text" and not hover:
            p.restore()
            return
        p.setPen(_pen(col, 1.0))
        p.setBrush(Qt.white if pd.optional else QBrush(col))
        p.drawEllipse(pos, 3.0, 3.0)
    p.restore()


def _paint_text(c: _Ctx, g: Geometry, hover):
    p = c.p
    f = font(15, bold=True)
    if g.round and hover:
        p.setPen(_pen(QColor(BOND.red(), BOND.green(), BOND.blue(), 70), 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(0, 0), g.radius, g.radius)
    p.setFont(f)
    p.setPen(INK)
    p.drawText(g.body.adjusted(-10, -4, 10, 4), Qt.AlignCenter, g.text)


def _paint_block(c: _Ctx, g: Geometry):
    p = c.p
    c.enter()
    p.setPen(_pen(BLOCK_EDGE, 1.3))
    p.setBrush(BLOCK_FILL)
    p.drawRoundedRect(QRectF(-g.w / 2, -g.h / 2, g.w, g.h), 3, 3)
    c.leave()
    text = g.text
    f = font(13)
    if g.comp.type == "Constant":
        v = str(g.comp.params.get("value", "1"))
        if len(v) <= 6:
            text = v
    if text in ("⟋̲̅",):
        text = "⟋"
    if g.fraction:
        ff = font(11)
        num, den = g.fraction
        c.text(QPointF(0, -8), num, ff, INK)
        c.text(QPointF(0, 8), den, ff, INK)
        fw = max(text_width(num, ff), text_width(den, ff)) + 6
        cc = g.T.map(QPointF(0, 0))
        p.setPen(_pen(INK, 1.0))
        p.drawLine(QPointF(cc.x() - fw / 2, cc.y()), QPointF(cc.x() + fw / 2, cc.y()))
    else:
        c.text(QPointF(0, 0), text, f, INK)
    if g.port_labels:
        lf = font(9)
        for pg in g.ports:
            if pg.pdef.kind not in ("in", "out"):
                continue
            q = pg.canon
            vx, vy = SIDE_VEC[pg.canon_side]
            inner = QPointF(q.x() - vx * 4, q.y() - vy * 4)
            align = Qt.AlignLeft if pg.canon_side == "left" else (
                Qt.AlignRight if pg.canon_side == "right" else Qt.AlignHCenter)
            if pg.canon_side in ("top", "bottom"):
                inner = QPointF(q.x(), q.y() - vy * 8)
            if g.comp.rotation % 180 == 0:
                if g.comp.flip and align in (Qt.AlignLeft, Qt.AlignRight):
                    align = Qt.AlignRight if align == Qt.AlignLeft else Qt.AlignLeft
                c.text(inner, pg.pdef.name, lf, MUTED, align, 80, 12)


def _paint_triangle(c: _Ctx, g: Geometry):
    p = c.p
    c.enter()
    w, h = g.w, g.h
    poly = QPolygonF([QPointF(-w / 2, -h / 2), QPointF(w / 2, 0), QPointF(-w / 2, h / 2)])
    p.setPen(_pen(BLOCK_EDGE, 1.3))
    p.setBrush(BLOCK_FILL)
    p.drawPolygon(poly)
    c.leave()
    text = g.text or "K"
    if g.comp.type == "Gain":
        v = str(g.comp.params.get("K", "K")).strip()
        if 0 < len(v) <= 5:
            text = v
    f = font(12 if len(text) <= 2 else 10, bold=len(text) <= 2)
    c.text(QPointF(-w / 6, 0), text, f, INK)


def _paint_round(c: _Ctx, g: Geometry):
    p = c.p
    r = g.w / 2
    p.setPen(_pen(BLOCK_EDGE, 1.3))
    p.setBrush(BLOCK_FILL)
    p.drawEllipse(QPointF(0, 0), r, r)
    c.text(QPointF(0, 0), g.text, font(16), INK)
    lf = font(13, bold=True)
    for pg in g.ports:
        if pg.pdef.label:
            q = pg.canon
            a = math.atan2(q.y(), q.x()) + math.radians(38)
            rr = r + 9
            pos = QPointF(rr * math.cos(a), rr * math.sin(a))
            lab = "−" if pg.pdef.label == "-" else pg.pdef.label
            c.text(pos, lab, lf, SIGNAL if lab == "+" else ERROR)


def _paint_port(c: _Ctx, g: Geometry):
    p = c.p
    c.enter()
    w, h = g.w, g.h
    poly = QPolygonF([QPointF(-w / 2, -h / 2), QPointF(w / 2 - 8, -h / 2), QPointF(w / 2, 0),
                      QPointF(w / 2 - 8, h / 2), QPointF(-w / 2, h / 2)])
    col = INK
    if g.pdefs:
        col = port_color(g.pdefs[0])
    p.setPen(_pen(col, 1.3))
    fill = QColor(col)
    fill.setAlpha(28)
    p.setBrush(fill)
    p.drawPolygon(poly)
    c.leave()
    c.text(QPointF(-3, 0), g.text, font(10, bold=True), col)


def _paint_submodel(c: _Ctx, g: Geometry):
    p = c.p
    comp = g.comp
    c.enter()
    p.setPen(_pen(SUB_EDGE, 1.5))
    p.setBrush(SUB_FILL)
    p.drawRoundedRect(QRectF(-g.w / 2, -g.h / 2, g.w, g.h), 8, 8)
    c.leave()
    many = len(comp.implementations or {}) > 1
    c.text(QPointF(0, -6 if many else 0), comp.name, font(12, bold=True), INK, Qt.AlignCenter, 300, 20)
    if many:
        c.text(QPointF(0, 9), f"[{comp.active}]", font(9, italic=True), MUTED, Qt.AlignCenter, 300, 14)
    if not g.port_labels:
        return
    if comp.rotation % 180 == 0:
        lf = font(9)
        for pg in g.ports:
            q = pg.canon
            side = pg.canon_side
            if comp.flip and side in ("left", "right"):
                side = "right" if side == "left" else "left"
            if side == "left":
                c.text(QPointF(q.x() + (4 if not comp.flip else -4), q.y()), pg.pdef.name, lf, MUTED,
                       Qt.AlignLeft, 80, 12)
            elif side == "right":
                c.text(QPointF(q.x() - (4 if not comp.flip else -4), q.y()), pg.pdef.name, lf, MUTED,
                       Qt.AlignRight, 80, 12)
            elif side == "top":
                c.text(QPointF(q.x(), q.y() + 8), pg.pdef.name, lf, MUTED)
            else:
                c.text(QPointF(q.x(), q.y() - 8), pg.pdef.name, lf, MUTED)


# --- iconic symbols ----------------------------------------------------------

def _domain_of(g: Geometry):
    for pd in g.pdefs:
        if pd.kind == "term":
            return pd.domain
    return None


def _symbol_body(name: str) -> QPainterPath:
    """Region covered by the symbol body (leads are not drawn inside it)."""
    path = QPainterPath()
    if name in ("vsource", "isource", "vsensor", "isensor", "tsource", "sensor"):
        path.addEllipse(QPointF(0, 0), 13, 13)
    elif name == "motor":
        path.addEllipse(QPointF(0, 0), 14, 14)
    elif name == "resistor":
        path.addRect(QRectF(-14, -5, 28, 10))
    elif name == "inductor":
        path.addRect(QRectF(-14, -8, 28, 10))
    elif name == "capacitor":
        path.addRect(QRectF(-3.5, -12, 7, 24))
    elif name == "ground":
        path.addRect(QRectF(-14, 0, 28, 14))
    elif name == "fixed":
        path.addRect(QRectF(-15, 0, 30, 12))
    elif name == "inertia":
        path.addRect(QRectF(-7, -17, 14, 34))
    elif name == "mass":
        path.addRect(QRectF(-14, -14, 28, 28))
    elif name == "damper":
        path.addRect(QRectF(-9, -9, 22, 18))
    elif name == "spring":
        path.addRect(QRectF(-14, -8, 28, 16))
    elif name == "gear":
        path.addEllipse(QPointF(-6, 0), 11, 11)
        path.addEllipse(QPointF(11, 0), 6, 6)
        path.addRect(QRectF(-6, -6, 17, 12))
    elif name == "wheel":
        path.addEllipse(QPointF(0, 0), 13, 13)
    else:
        path.addRect(QRectF(-16, -16, 32, 32))
    return path


def _paint_symbol(c: _Ctx, g: Geometry, connected):
    p = c.p
    name = g.icon.get("name", "")
    dom = _domain_of(g)
    dcol = DOMAIN.get(dom, INK)
    c.enter()
    # leads: from each port towards the centre, outside the body only
    body = _symbol_body(name)
    full = QPainterPath()
    full.addRect(QRectF(-60, -60, 120, 120))
    p.save()
    p.setClipPath(full.subtracted(body))
    for pg in g.ports:
        pd = pg.pdef
        col = port_color(pd)
        style = Qt.DashLine if (pd.optional and pd.name not in connected) else Qt.SolidLine
        p.setPen(_pen(col, 1.6 if pd.kind == "term" else 1.3, style))
        q = pg.canon
        if name == "gear":
            tgt = QPointF(-6, 0) if q.x() < 0 else QPointF(11, 0)
        else:
            tgt = QPointF(0, 0)
        p.drawLine(q, tgt)
    p.restore()
    pen = _pen(INK, 1.5)
    p.setPen(pen)
    p.setBrush(FILL)
    T = None
    if name in ("vsource", "isource", "vsensor", "isensor", "tsource"):
        p.drawEllipse(QPointF(0, 0), 13, 13)
        if name == "isource":
            pp, pn = g.port("p"), g.port("n")
            a, b = (pn.canon, pp.canon) if pp and pn else (QPointF(0, 8), QPointF(0, -8))
            dx, dy = b.x() - a.x(), b.y() - a.y()
            d = math.hypot(dx, dy) or 1
            ux, uy = dx / d, dy / d
            s, e = QPointF(-ux * 8, -uy * 8), QPointF(ux * 8, uy * 8)
            p.drawLine(s, e)
            p.setBrush(INK)
            p.drawPolygon(QPolygonF([e, QPointF(e.x() - ux * 5 - uy * 3.5, e.y() - uy * 5 + ux * 3.5),
                                     QPointF(e.x() - ux * 5 + uy * 3.5, e.y() - uy * 5 - ux * 3.5)]))
        elif name == "vsource" and dom == "electric":
            pp, pn = g.port("p"), g.port("n")
            if pp and pn:
                for q, s in ((pp.canon, "+"), (pn.canon, "−")):
                    ln = math.hypot(q.x(), q.y()) or 1
                    T = (QPointF(q.x() / ln * 6.5, q.y() / ln * 6.5), s)
                    c.leave()
                    c.text(T[0], s, font(12, bold=True), INK)
                    c.enter()
        else:
            label = {"vsource": {"rotation": "ω", "translation": "v"}.get(dom, "~"),
                     "vsensor": "V", "isensor": "A",
                     "tsource": {"rotation": "T", "translation": "F"}.get(dom, "T")}.get(name, "")
            c.leave()
            c.text(QPointF(0, 0), label, font(13, bold=True), dcol if name in ("vsource", "tsource") else INK)
            c.enter()
    elif name == "sensor":
        p.drawEllipse(QPointF(0, 0), 13, 13)
        p.setPen(_pen(INK, 1.0))
        for ang in (-150, -120, -90, -60, -30):
            a = math.radians(ang)
            p.drawLine(QPointF(10 * math.cos(a), 10 * math.sin(a)), QPointF(13 * math.cos(a), 13 * math.sin(a)))
        p.setPen(_pen(ERROR, 1.4))
        p.drawLine(QPointF(0, 2), QPointF(6, -8))
        p.setBrush(INK)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(0, 2), 1.8, 1.8)
        outs = [pg.pdef.name for pg in g.ports if pg.pdef.kind == "out"]
        if outs:
            c.leave()
            c.text(QPointF(0, 7.5), _SHORT.get(outs[0], outs[0][:2]), font(8, bold=True), MUTED)
            c.enter()
    elif name == "motor":
        p.setPen(_pen(INK, 1.6))
        p.drawEllipse(QPointF(0, 0), 14, 14)
        c.leave()
        c.text(QPointF(0, 0), "M", font(14, bold=True), INK)
        c.enter()
    elif name == "resistor":
        p.drawRect(QRectF(-14, -5, 28, 10))
    elif name == "inductor":
        p.setBrush(Qt.NoBrush)
        path = QPainterPath(QPointF(-14, 2))
        for i in range(4):
            x0 = -14 + 7 * i
            path.arcTo(QRectF(x0, -5, 7, 14), 180, -180)
        p.drawPath(path)
        p.setBrush(INK)
    elif name == "capacitor":
        p.setPen(_pen(INK, 2.2))
        p.drawLine(QPointF(-3.5, -11), QPointF(-3.5, 11))
        p.drawLine(QPointF(3.5, -11), QPointF(3.5, 11))
    elif name == "ground":
        p.setPen(_pen(INK, 1.6))
        p.drawLine(QPointF(0, -2), QPointF(0, 0))
        p.drawLine(QPointF(-13, 0), QPointF(13, 0))
        p.drawLine(QPointF(-8.5, 5), QPointF(8.5, 5))
        p.drawLine(QPointF(-4, 10), QPointF(4, 10))
    elif name == "fixed":
        p.setPen(_pen(dcol if dom else INK, 1.8))
        p.drawLine(QPointF(-15, 0), QPointF(15, 0))
        p.setPen(_pen(INK, 1.0))
        for x in range(-12, 18, 6):
            p.drawLine(QPointF(x, 1), QPointF(x - 6, 9))
    elif name == "inertia":
        p.setBrush(QColor("#d9e8dc") if dom == "rotation" else QColor("#f6e3cf"))
        p.drawRoundedRect(QRectF(-7, -17, 14, 34), 2, 2)
    elif name == "mass":
        p.setBrush(QColor("#f6e3cf") if dom == "translation" else QColor("#d9e8dc"))
        p.drawRect(QRectF(-14, -14, 28, 28))
        c.leave()
        c.text(QPointF(0, 0), "m", font(13, bold=True, italic=True), INK)
        c.enter()
    elif name == "damper":
        p.setBrush(Qt.NoBrush)
        p.drawPolyline(QPolygonF([QPointF(13, -9), QPointF(-9, -9), QPointF(-9, 9), QPointF(13, 9)]))
        p.drawLine(QPointF(2, -6), QPointF(2, 6))
        p.drawLine(QPointF(2, 0), QPointF(13, 0))
        p.setPen(_pen(INK, 1.5))
        # rod to the right lead
        p.drawLine(QPointF(13, 0), QPointF(14, 0))
    elif name == "spring":
        p.setBrush(Qt.NoBrush)
        pts = [QPointF(-14, 0)]
        n = 6
        for i in range(n):
            x = -14 + 28 * (i + 0.5) / n
            pts.append(QPointF(x, -7 if i % 2 == 0 else 7))
        pts.append(QPointF(14, 0))
        p.drawPolyline(QPolygonF(pts))
    elif name == "gear":
        for cx, r in ((-6, 11), (11, 6)):
            p.setPen(_pen(INK, 1.0))
            teeth = 12 if r > 8 else 7
            for i in range(teeth):
                a = 2 * math.pi * i / teeth
                p.drawLine(QPointF(cx + r * math.cos(a), r * math.sin(a)),
                           QPointF(cx + (r + 2.5) * math.cos(a), (r + 2.5) * math.sin(a)))
            p.setPen(_pen(INK, 1.4))
            p.setBrush(QColor("#e9eef3"))
            p.drawEllipse(QPointF(cx, 0), r, r)
            p.setBrush(INK)
            p.drawEllipse(QPointF(cx, 0), 1.5, 1.5)
    elif name == "wheel":
        p.setBrush(FILL)
        p.drawEllipse(QPointF(0, 0), 13, 13)
        p.setPen(_pen(INK, 1.0))
        for ang in (0, 60, 120):
            a = math.radians(ang)
            p.drawLine(QPointF(-13 * math.cos(a), -13 * math.sin(a)), QPointF(13 * math.cos(a), 13 * math.sin(a)))
        p.setBrush(INK)
        p.drawEllipse(QPointF(0, 0), 2.2, 2.2)
        p.setPen(_pen(DOMAIN["translation"], 1.6))
        p.drawLine(QPointF(-15, 16), QPointF(15, 16))
    else:
        p.setBrush(BLOCK_FILL)
        p.drawRect(QRectF(-16, -16, 32, 32))
        c.leave()
        c.text(QPointF(0, 0), g.comp.type[:4], font(10), INK)
        c.enter()
    c.leave()


# ----------------------------------------------------------------------------
# previews for the library


def type_pixmap(key: str, size: int = 28, dpr: float = 2.0) -> QPixmap:
    if key == mdl.SUBMODEL:
        comp = mdl.Component(mdl.SUBMODEL, "Sub", (0, 0))
        comp.implementations = {"default": mdl.Diagram()}
        comp.active = "default"
    else:
        ct = lib.get(key)
        comp = mdl.Component(key, ct.key, (0, 0), ct.default_params())
    pm = QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    try:
        g = Geometry(comp)
        if comp.is_submodel:
            p.translate(size / 2, size / 2)
            p.setPen(_pen(SUB_EDGE, 1.4))
            p.setBrush(SUB_FILL)
            p.drawRoundedRect(QRectF(-size / 2 + 2, -size / 3, size - 4, size * 2 / 3), 4, 4)
        else:
            rect = g.body.adjusted(-6, -6, 6, 6)
            if g.kind == "text":
                rect = g.body.adjusted(-2, -2, 2, 2)
            s = min(size / rect.width(), size / rect.height(), 1.0 if g.kind == "text" else 1.2)
            p.translate(size / 2, size / 2)
            p.scale(s, s)
            p.translate(-rect.center())
            paint_component(p, g, show_ports=(g.kind != "text"))
    finally:
        p.end()
    return pm


def default_label_visible(comp, g: Geometry) -> bool:
    if comp.is_submodel:
        return False
    if g.kind == "text":
        if g.round:
            return False
        return comp.name != g.text
    return True


_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _coeffs(text: str):
    t = str(text).strip()
    if t.startswith("[") and t.endswith("]"):
        t = t[1:-1]
    toks = [x for x in re.split(r"[\s,;]+", t) if x]
    try:
        return [float(x) for x in toks]
    except ValueError:
        return None


def poly_text(text: str, var: str = "s") -> str | None:
    """'[1 2 0]' -> 's² + 2s' (None when the coefficients are not plain numbers)."""
    cs = _coeffs(text)
    if cs is None:
        t = str(text).strip()
        return t if len(t) <= 14 else None
    while len(cs) > 1 and cs[0] == 0:
        cs.pop(0)
    if not cs:
        return None
    n = len(cs) - 1
    out = ""
    for i, c in enumerate(cs):
        pw = n - i
        if c == 0 and (out or pw > 0):
            continue
        mag = abs(c)
        cstr = "" if (mag == 1 and pw > 0) else f"{mag:.4g}"
        vstr = "" if pw == 0 else (var if pw == 1 else var + str(pw).translate(_SUP))
        term = cstr + vstr
        if not out:
            out = ("−" if c < 0 else "") + term
        else:
            out += (" − " if c < 0 else " + ") + term
    return out or "0"


def tf_fraction(comp):
    if comp.type not in ("TransferFunction", "DiscreteTransferFunction"):
        return None
    var = "z" if comp.type.startswith("Discrete") else "s"
    num = poly_text(comp.params.get("numerator", "[1]"), var)
    den = poly_text(comp.params.get("denominator", "[1 1]"), var)
    if not num or not den or max(len(num), len(den)) > 26:
        return None
    return num, den
