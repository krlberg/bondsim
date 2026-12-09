"""Diagram editor: graphics items, scene, view and the editor widget.

The editor never keeps its own copy of the model.  It displays the diagram at
``path`` (a list of submodel component ids starting at the main diagram) of
``session.project`` and every edit goes::

    editor.push_undo()          # snapshot for undo
    ... change session.project ...
    session.mark_changed()      # -> projectChanged -> editor.sync()

``sync()`` updates the scene incrementally (items are keyed by component /
connection / annotation id) so selection and item identity survive edits,
undo and redo.
"""
from __future__ import annotations

import json
import math
import os

from PySide6.QtCore import QEvent, QLineF, QMimeData, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPainterPathStroker, QPen,
                           QPolygonF)
from PySide6.QtWidgets import (QApplication, QComboBox, QFrame, QGraphicsItem, QGraphicsLineItem,
                               QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsTextItem, QGraphicsView,
                               QHBoxLayout, QLabel, QMenu, QToolButton, QVBoxLayout, QWidget)

import shiboken6

from ..core import library as lib
from ..core import model as mdl
from . import icons
from .icons import BOND, DOMAIN, ERROR, SELECT, SIGNAL, Geometry

MIME_TYPE = "application/x-bondsim-type"
MIME_COMPONENTS = "application/x-bondsim-components"
GRID = 5.0
MAX_UNDO = 200


def _snap(v: float, g: float = GRID) -> float:
    return round(v / g) * g


def _dist(a: QPointF, b: QPointF) -> float:
    return math.hypot(a.x() - b.x(), a.y() - b.y())


# ============================================================================
# items


class ComponentItem(QGraphicsItem):
    """A component (or submodel) on the canvas."""

    def __init__(self, comp: mdl.Component):
        super().__init__()
        self.cid = comp.id
        self.comp = comp
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable
                      | QGraphicsItem.ItemSendsGeometryChanges)
        self.setAcceptHoverEvents(True)
        self.setZValue(2)
        self.hover = False
        self.error = False
        self.connected: set = set()
        self.dirs: list = []                    # directions (unit vectors) of attached lines
        self.target_port: str | None = None     # highlighted while connecting
        self.label = QGraphicsSimpleTextItem(self)
        lf = QFont()
        lf.setPixelSize(11)
        self.label.setFont(lf)
        self.label.setBrush(QBrush(icons.MUTED))
        self.g = Geometry(comp)
        self.refresh(comp)

    # -- model sync -----------------------------------------------------
    def refresh(self, comp: mdl.Component, connected: set | None = None, dirs: list | None = None):
        self.prepareGeometryChange()
        self.comp = comp
        self.g = Geometry(comp)
        if connected is not None:
            self.connected = connected
        if dirs is not None:
            self.dirs = dirs
        self.setToolTip(self._tooltip())
        self._place_label()
        if self.pos() != QPointF(*comp.pos):
            self.setPos(QPointF(*comp.pos))
        self.update()

    def _tooltip(self):
        c = self.comp
        if c.is_submodel:
            return f"<b>{c.name}</b> (submodel, implementation '{c.active}')<br>double-click to open"
        try:
            ct = lib.get(c.type)
            return f"<b>{c.name}</b>: {ct.name}<br>{ct.desc}"
        except KeyError:
            return c.name

    def _place_label(self):
        g = self.g
        show = icons.default_label_visible(self.comp, g)
        self.label.setVisible(show)
        if not show:
            return
        self.label.setText(self.comp.name)
        br = self.label.boundingRect()
        body = g.body
        dirs = list(self.dirs)
        for pg in g.ports:
            if pg.pdef.name in self.connected and not g.clip:
                v = icons.SIDE_VEC[pg.side]
                dirs.append(v)
        gap = 1 if g.kind == "text" else 3
        bw, bh = br.width(), br.height()
        k = 0.7071
        cands = {"bottom": ((0, 1), -bw / 2, body.bottom() + gap),
                 "top": ((0, -1), -bw / 2, body.top() - bh - gap),
                 "right": ((1, 0), body.right() + 6, -bh / 2),
                 "left": ((-1, 0), body.left() - bw - 6, -bh / 2),
                 "bottom-right": ((k, k), body.right() - 2, body.bottom() - 2),
                 "top-right": ((k, -k), body.right() - 2, body.top() - bh + 2),
                 "bottom-left": ((-k, k), body.left() - bw + 2, body.bottom() - 2),
                 "top-left": ((-k, -k), body.left() - bw + 2, body.top() - bh + 2)}
        port_sides = set() if g.clip else {pg.side for pg in g.ports}

        def free(side, limit):
            v = cands[side][0]
            return all(v[0] * d[0] + v[1] * d[1] < limit for d in dirs)

        choice = None
        for side in ("bottom", "top", "right", "left"):
            if side not in port_sides and free(side, 0.6):
                choice = side
                break
        if choice is None:
            for side in ("bottom-right", "top-right", "bottom-left", "top-left"):
                if free(side, 0.8):
                    choice = side
                    break
        if choice is None:
            choice = next((sd for sd in ("bottom", "top", "right", "left") if free(sd, 0.6)), "bottom")
        _v, x, y = cands[choice]
        self.label.setPos(x, y)

    # -- geometry ---------------------------------------------------------
    def boundingRect(self) -> QRectF:
        r = self.g.body.adjusted(-12, -12, 12, 12)
        if self.g.kind == "submodel" and not self.g.port_labels:
            r = r.adjusted(-110, -24, 110, 24)
        if self.g.kind == "text" and self.g.round:
            r = r.adjusted(-4, -4, 4, 4)
        return r

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        if self.g.kind == "text" and self.g.round:
            path.addEllipse(QPointF(0, 0), self.g.radius + 7, self.g.radius + 7)
        else:
            path.addRect(self.g.body.adjusted(-7, -7, 7, 7))
        return path

    def paint(self, painter, option, widget=None):
        icons.paint_component(painter, self.g, self.isSelected(), self.hover, frozenset(self.connected),
                              error=self.error)
        if self.target_port:
            pg = self.g.port(self.target_port)
            if pg is not None:
                painter.setRenderHint(QPainter.Antialiasing)
                painter.setPen(QPen(QColor("#18a34a"), 2.0))
                painter.setBrush(Qt.NoBrush)
                if pg.pdef.kind == "junction" or self.g.kind == "text":
                    if self.g.round:
                        painter.drawEllipse(QPointF(0, 0), self.g.radius + 4, self.g.radius + 4)
                    else:
                        painter.drawRoundedRect(self.g.body.adjusted(-4, -4, 4, 4), 4, 4)
                else:
                    painter.drawEllipse(pg.pos, 6, 6)

    # -- ports ----------------------------------------------------------------
    def port_at(self, local: QPointF, tol: float = 7.5):
        """Port under ``local`` (item coordinates) or None.  For bond-graph text
        items the rim of the item also counts (nearest port)."""
        best, bd = None, tol
        for pg in self.g.ports:
            if pg.pdef.kind == "junction":
                continue
            d = _dist(pg.pos, local)
            if d <= bd:
                best, bd = pg, d
        if best is not None:
            return best
        if self.g.kind == "text":
            if self.g.round:
                r = math.hypot(local.x(), local.y())
                rim = r > self.g.radius - 3
            else:
                inner = self.g.body.adjusted(4, 4, -4, -4)
                rim = not inner.contains(local)
            if rim and self.g.ports:
                return min(self.g.ports, key=lambda pg: _dist(pg.pos, local)
                           if pg.pdef.kind != "junction" else 0.0)
        return None

    def port_scene_pos(self, name: str) -> QPointF:
        pg = self.g.port(name)
        return self.mapToScene(pg.pos if pg is not None else QPointF(0, 0))

    def endpoint(self, name: str, toward: QPointF) -> QPointF:
        """Scene point where a connection to port ``name`` ends, heading to ``toward``."""
        if self.g.clip:
            local = self.mapFromScene(toward)
            return self.mapToScene(self.g.outline_point(local))
        return self.port_scene_pos(name)

    def anchor(self, name: str) -> QPointF:
        """Reference point for the direction of a connection (centre for clipped items)."""
        if self.g.clip:
            return self.scenePos()
        return self.port_scene_pos(name)

    # -- events ---------------------------------------------------------------
    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionChange and self.scene() is not None:
            if self.scene().mouseGrabberItem() is not None:
                return QPointF(_snap(value.x()), _snap(value.y()))
        if change == QGraphicsItem.ItemPositionHasChanged and self.scene() is not None:
            self.scene().item_moved(self)
        if change == QGraphicsItem.ItemSelectedHasChanged:
            self.update()
        return super().itemChange(change, value)

    def hoverEnterEvent(self, event):
        self.hover = True
        self.update()

    def hoverMoveEvent(self, event):
        pg = self.port_at(event.pos())
        self.setCursor(Qt.CrossCursor if pg is not None else Qt.ArrowCursor)
        if not self.hover:
            self.hover = True
            self.update()

    def hoverLeaveEvent(self, event):
        self.hover = False
        self.unsetCursor()
        self.update()

    def mousePressEvent(self, event):
        sc = self.scene()
        if event.button() == Qt.LeftButton and not (event.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier)):
            pg = self.port_at(event.pos())
            if pg is not None:
                sc.start_connection(self, pg.pdef.name, event.scenePos())
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        sc = self.scene()
        if sc.connecting is not None:
            sc.update_connection(event.scenePos())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        sc = self.scene()
        if sc.connecting is not None:
            sc.finish_connection(event.scenePos())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        self.scene().editor.item_double_clicked(self)
        event.accept()

    def contextMenuEvent(self, event):
        if not self.isSelected():
            self.scene().clearSelection()
            self.setSelected(True)
        self.scene().editor.show_context_menu(event.screenPos(), self)
        event.accept()


class ConnectionItem(QGraphicsItem):
    """Signal line, bond (half arrow) or iconic terminal link."""

    def __init__(self, cn: mdl.Connection):
        super().__init__()
        self.cid = cn.id
        self.cn = cn
        self.kind = "signal"
        self.domain = None
        self.dangling = False
        self.setFlags(QGraphicsItem.ItemIsSelectable)
        self.setZValue(1)
        self.setAcceptHoverEvents(True)
        self._path = QPainterPath()
        self._pts: list[QPointF] = []
        self._head = QPolygonF()
        self.stroke: str | None = None     # causal stroke end of a bond: 'src' | 'dst'
        self._stroke = QPolygonF()
        self._drag: int | None = None
        self._drag_started = False
        self._hover = False

    def refresh(self, cn: mdl.Connection, diagram: mdl.Diagram):
        self.cn = cn
        self.dangling = False
        try:
            self.kind = mdl.connection_kind(diagram, cn)
        except Exception:
            self.kind = "signal"
        self.domain = None
        a = diagram.components.get(cn.src[0])
        b = diagram.components.get(cn.dst[0])
        if a is None or b is None:
            self.dangling = True
        else:
            pa, pb = mdl.port_def(a, cn.src[1]), mdl.port_def(b, cn.dst[1])
            if pa is None or pb is None:
                self.dangling = True
            elif pa.kind == "term":
                self.domain = pa.domain
        self.setToolTip(self._tooltip(diagram))
        self.update_path()

    def _tooltip(self, dg):
        def nm(end):
            c = dg.components.get(end[0])
            return f"{c.name if c else '?'}.{end[1]}"
        kind = {"signal": "signal", "bond": "bond (power →)", "term": f"{self.domain or ''} connection"}[self.kind]
        tip = f"{nm(self.cn.src)} → {nm(self.cn.dst)}  ({kind})"
        if self.dangling:
            tip += "<br><b>port missing</b>: delete this connection or fix the component"
        return tip + "<br>Shift-click: add bend point · right-click: straighten"

    # -- geometry ---------------------------------------------------------
    def _live_points(self) -> list[QPointF]:
        sc = self.scene()
        pts = [QPointF(p[0], p[1]) for p in self.cn.points]
        if sc is None or not pts:
            return pts
        a = sc.comp_items.get(self.cn.src[0])
        b = sc.comp_items.get(self.cn.dst[0])
        if a is not None and b is not None and a.isSelected() and b.isSelected():
            d = a.pos() - QPointF(*a.comp.pos)
            if abs(d.x()) > 0.01 or abs(d.y()) > 0.01:
                pts = [p + d for p in pts]
        return pts

    def update_path(self):
        sc = self.scene()
        if sc is None:
            return
        a = sc.comp_items.get(self.cn.src[0])
        b = sc.comp_items.get(self.cn.dst[0])
        self.prepareGeometryChange()
        if a is None or b is None:
            self._pts = []
            self._path = QPainterPath()
            self._head = QPolygonF()
            return
        bends = self._live_points()
        ra = bends[0] if bends else b.anchor(self.cn.dst[1])
        rb = bends[-1] if bends else a.anchor(self.cn.src[1])
        pa = a.endpoint(self.cn.src[1], ra) if not self.dangling or a.g.port(self.cn.src[1]) else a.scenePos()
        pb = b.endpoint(self.cn.dst[1], rb) if not self.dangling or b.g.port(self.cn.dst[1]) else b.scenePos()
        pts = [pa] + bends + [pb]
        self._pts = pts
        path = QPainterPath(pts[0])
        for p in pts[1:]:
            path.lineTo(p)
        self._head = QPolygonF()
        last, prev = pts[-1], pts[-2]
        dx, dy = last.x() - prev.x(), last.y() - prev.y()
        d = math.hypot(dx, dy)
        if d > 1e-6 and not self.dangling:
            ux, uy = dx / d, dy / d
            if self.kind == "signal":
                L, W = 9.0, 4.0
                base = QPointF(last.x() - ux * L, last.y() - uy * L)
                self._head = QPolygonF([last, QPointF(base.x() + uy * W, base.y() - ux * W),
                                        QPointF(base.x() - uy * W, base.y() + ux * W)])
                # shorten the line so it does not stick through the arrow tip
                path = QPainterPath(pts[0])
                for p in pts[1:-1]:
                    path.lineTo(p)
                path.lineTo(QPointF(last.x() - ux * (L - 1), last.y() - uy * (L - 1)))
            elif self.kind == "bond":
                L, W = 11.0, 6.0
                # half arrow on the left-hand side of the power direction
                barb = QPointF(last.x() - ux * L + uy * W, last.y() - uy * L - ux * W)
                self._head = QPolygonF([last, barb])
        self._stroke = QPolygonF()
        if self.kind == "bond" and self.stroke and not self.dangling and len(pts) >= 2:
            if self.stroke == "dst":
                end, nxt = pts[-1], pts[-2]
            else:
                end, nxt = pts[0], pts[1]
            dx, dy = end.x() - nxt.x(), end.y() - nxt.y()
            d = math.hypot(dx, dy)
            if d > 1e-6:
                W = 7.0
                nx, ny = -dy / d * W, dx / d * W
                self._stroke = QPolygonF([QPointF(end.x() + nx, end.y() + ny),
                                          QPointF(end.x() - nx, end.y() - ny)])
        self._path = path
        self.update()

    def boundingRect(self) -> QRectF:
        r = self._path.boundingRect().adjusted(-10, -10, 10, 10)
        if not self._head.isEmpty():
            r = r.united(self._head.boundingRect().adjusted(-4, -4, 4, 4))
        if not self._stroke.isEmpty():
            r = r.united(self._stroke.boundingRect().adjusted(-4, -4, 4, 4))
        return r

    def shape(self) -> QPainterPath:
        s = QPainterPathStroker()
        s.setWidth(9)
        p = s.createStroke(self._path)
        for q in self._pts[1:-1]:
            p.addEllipse(q, 6, 6)
        return p

    def _color(self) -> QColor:
        if self.dangling:
            return ERROR
        if self.kind == "bond":
            return BOND
        if self.kind == "term":
            return DOMAIN.get(self.domain, DOMAIN[None])
        return SIGNAL

    def paint(self, painter, option, widget=None):
        if not self._pts:
            return
        painter.setRenderHint(QPainter.Antialiasing)
        col = self._color()
        if self.isSelected() or self._hover:
            hl = QColor(SELECT)
            hl.setAlpha(70 if self.isSelected() else 35)
            pen = QPen(hl, 7)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            painter.drawPath(self._path)
        width = {"bond": 1.6, "term": 2.0}.get(self.kind, 1.4)
        pen = QPen(col, width, Qt.DashLine if self.dangling else Qt.SolidLine)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(self._path)
        if not self._head.isEmpty():
            if self.kind == "signal":
                painter.setPen(QPen(col, 1.0))
                painter.setBrush(col)
                painter.drawPolygon(self._head)
            else:
                painter.drawPolyline(self._head)
        if not self._stroke.isEmpty():
            painter.drawPolyline(self._stroke)
        if self.kind == "term" and not self.dangling:
            painter.setPen(Qt.NoPen)
            painter.setBrush(col)
            for q in (self._pts[0], self._pts[-1]):
                painter.drawEllipse(q, 2.2, 2.2)
        if self.isSelected():
            painter.setPen(QPen(SELECT, 1.2))
            painter.setBrush(Qt.white)
            for q in self._pts[1:-1]:
                painter.drawRect(QRectF(q.x() - 3.5, q.y() - 3.5, 7, 7))

    # -- interaction --------------------------------------------------------
    def _handle_at(self, scene_pos: QPointF):
        for i, q in enumerate(self._pts[1:-1]):
            if _dist(q, scene_pos) < 7:
                return i
        return None

    def _insert_index(self, scene_pos: QPointF) -> int:
        best, bi = 1e18, 0
        for i in range(len(self._pts) - 1):
            d = _seg_dist(scene_pos, self._pts[i], self._pts[i + 1])
            if d < best:
                best, bi = d, i
        return bi

    def add_bend(self, scene_pos: QPointF):
        ed = self.scene().editor
        i = self._insert_index(scene_pos)
        ed.push_undo()
        self.cn.points.insert(i, [_snap(scene_pos.x()), _snap(scene_pos.y())])
        ed.session.mark_changed()

    def hoverEnterEvent(self, event):
        self._hover = True
        self.update()

    def hoverMoveEvent(self, event):
        self.setCursor(Qt.SizeAllCursor if self.isSelected() and self._handle_at(event.scenePos()) is not None
                       else Qt.PointingHandCursor)

    def hoverLeaveEvent(self, event):
        self._hover = False
        self.unsetCursor()
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            if event.modifiers() & Qt.ShiftModifier:
                self.add_bend(event.scenePos())
                event.accept()
                return
            if self.isSelected():
                h = self._handle_at(event.scenePos())
                if h is not None:
                    self._drag = h
                    self._drag_started = False
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            ed = self.scene().editor
            if not self._drag_started:
                ed.push_undo()
                self._drag_started = True
            p = event.scenePos()
            self.cn.points[self._drag] = [_snap(p.x()), _snap(p.y())]
            self.update_path()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag is not None:
            started = self._drag_started
            self._drag = None
            self._drag_started = False
            if started:
                self.scene().editor.session.mark_changed()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        h = self._handle_at(event.scenePos())
        if h is not None:      # double-click a bend point removes it
            ed = self.scene().editor
            ed.push_undo()
            del self.cn.points[h]
            ed.session.mark_changed()
        event.accept()

    def contextMenuEvent(self, event):
        if not self.isSelected():
            self.scene().clearSelection()
            self.setSelected(True)
        self.scene().editor.show_context_menu(event.screenPos(), self, event.scenePos())
        event.accept()


def _seg_dist(p: QPointF, a: QPointF, b: QPointF) -> float:
    ax, ay, bx, by = a.x(), a.y(), b.x(), b.y()
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((p.x() - ax) * dx + (p.y() - ay) * dy) / L2))
    return math.hypot(p.x() - (ax + t * dx), p.y() - (ay + t * dy))


class AnnotationItem(QGraphicsTextItem):
    """Free text on the canvas; double-click to edit."""

    def __init__(self, ann: mdl.Annotation):
        super().__init__()
        self.cid = ann.id
        self.ann = ann
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable
                      | QGraphicsItem.ItemSendsGeometryChanges)
        self.setZValue(3)
        self._editing = False
        self.refresh(ann)

    def refresh(self, ann: mdl.Annotation):
        self.ann = ann
        if not self._editing and self.toPlainText() != ann.text:
            self.setPlainText(ann.text)
        f = QFont()
        f.setPixelSize(int(max(6, ann.size * 1.3)))
        self.setFont(f)
        self.setDefaultTextColor(QColor(ann.color))
        if self.pos() != QPointF(*ann.pos):
            self.setPos(QPointF(*ann.pos))

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionChange and self.scene() is not None:
            if self.scene().mouseGrabberItem() is not None:
                return QPointF(_snap(value.x()), _snap(value.y()))
        return super().itemChange(change, value)

    def start_edit(self):
        self._editing = True
        self.setTextInteractionFlags(Qt.TextEditorInteraction)
        self.setFocus(Qt.MouseFocusReason)
        cur = self.textCursor()
        cur.select(cur.SelectionType.Document)
        self.setTextCursor(cur)

    def finish_edit(self):
        if not self._editing:
            return
        self._editing = False
        self.setTextInteractionFlags(Qt.NoTextInteraction)
        cur = self.textCursor()
        cur.clearSelection()
        self.setTextCursor(cur)
        text = self.toPlainText()
        if text != self.ann.text and self.scene() is not None:
            ed = self.scene().editor
            ed.push_undo()
            self.ann.text = text
            ed.session.mark_changed()

    def mouseDoubleClickEvent(self, event):
        if not self._editing:
            self.start_edit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.finish_edit()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.clearFocus()
            return
        super().keyPressEvent(event)

    def contextMenuEvent(self, event):
        if not self.isSelected():
            self.scene().clearSelection()
            self.setSelected(True)
        self.scene().editor.show_context_menu(event.screenPos(), self)
        event.accept()


# ============================================================================
# scene


class DiagramScene(QGraphicsScene):
    def __init__(self, editor: "DiagramEditor"):
        super().__init__()
        self.editor = editor
        self.comp_items: dict[str, ComponentItem] = {}
        self.conn_items: dict[str, ConnectionItem] = {}
        self.ann_items: dict[str, AnnotationItem] = {}
        self.attached: dict[str, set] = {}
        self.connecting: dict | None = None
        self.key = None
        self.show_grid = True
        self.setItemIndexMethod(QGraphicsScene.NoIndex)

    # -- sync -------------------------------------------------------------
    def reset(self):
        self.cancel_connection()
        self.clear()
        self.comp_items.clear()
        self.conn_items.clear()
        self.ann_items.clear()
        self.attached.clear()

    def sync(self, dg: mdl.Diagram, key):
        if key != self.key:
            self.reset()
            self.key = key
        connected: dict[str, set] = {}
        dirs: dict[str, list] = {}
        self.attached = {}
        comps = dg.components
        for cn in dg.connections:
            for end, other, ref in ((cn.src, cn.dst, cn.points[0] if cn.points else None),
                                    (cn.dst, cn.src, cn.points[-1] if cn.points else None)):
                connected.setdefault(end[0], set()).add(end[1])
                self.attached.setdefault(end[0], set()).add(cn.id)
                a, b = comps.get(end[0]), comps.get(other[0])
                if a is None or b is None:
                    continue
                tx, ty = (ref[0], ref[1]) if ref else b.pos
                dx, dy = tx - a.pos[0], ty - a.pos[1]
                d = math.hypot(dx, dy)
                if d > 1e-6:
                    dirs.setdefault(end[0], []).append((dx / d, dy / d))
        # components
        for cid in list(self.comp_items):
            if cid not in dg.components:
                self.removeItem(self.comp_items.pop(cid))
        for cid, comp in dg.components.items():
            it = self.comp_items.get(cid)
            if it is None:
                it = ComponentItem(comp)
                self.comp_items[cid] = it
                self.addItem(it)
            it.refresh(comp, connected.get(cid, set()), dirs.get(cid, []))
        # connections
        ids = {cn.id for cn in dg.connections}
        for cid in list(self.conn_items):
            if cid not in ids:
                self.removeItem(self.conn_items.pop(cid))
        for cn in dg.connections:
            it = self.conn_items.get(cn.id)
            if it is None:
                it = ConnectionItem(cn)
                self.conn_items[cn.id] = it
                self.addItem(it)
            it.refresh(cn, dg)
        # annotations
        aids = {a.id for a in dg.annotations}
        for cid in list(self.ann_items):
            if cid not in aids:
                self.removeItem(self.ann_items.pop(cid))
        for a in dg.annotations:
            it = self.ann_items.get(a.id)
            if it is None:
                it = AnnotationItem(a)
                self.ann_items[a.id] = it
                self.addItem(it)
            else:
                it.refresh(a)
        r = self.itemsBoundingRect()
        if r.isNull():
            r = QRectF(-400, -300, 800, 600)
        self.setSceneRect(r.adjusted(-1500, -1500, 1500, 1500))

    def item_moved(self, item: ComponentItem):
        for cid in self.attached.get(item.cid, ()):
            ci = self.conn_items.get(cid)
            if ci is not None:
                ci.update_path()

    # -- connecting ---------------------------------------------------------
    def start_connection(self, item: ComponentItem, port: str, scene_pos: QPointF | None = None):
        self.cancel_connection()
        line = QGraphicsLineItem()
        pg = item.g.port(port)
        col = icons.port_color(pg.pdef) if pg else SIGNAL
        pen = QPen(col, 1.4, Qt.DashLine)
        line.setPen(pen)
        line.setZValue(10)
        self.addItem(line)
        self.connecting = {"item": item, "port": port, "line": line, "target": None}
        self.update_connection(scene_pos if scene_pos is not None else item.port_scene_pos(port))

    def _target_at(self, scene_pos: QPointF):
        src = self.connecting["item"]
        rect = QRectF(scene_pos.x() - 5, scene_pos.y() - 5, 10, 10)
        for it in self.items(rect):
            if isinstance(it, QGraphicsSimpleTextItem) and isinstance(it.parentItem(), ComponentItem):
                it = it.parentItem()
            if isinstance(it, ComponentItem) and it is not src:
                return it
        return None

    def best_port(self, target: ComponentItem, scene_pos: QPointF):
        """Port of ``target`` to connect to: the one under the cursor when it fits,
        otherwise the nearest compatible one."""
        src = self.connecting["item"]
        a = (src.cid, self.connecting["port"])
        dg = self.editor.current_diagram()
        local = target.mapFromScene(scene_pos)
        hit = target.port_at(local, tol=9)
        if hit is not None and mdl.can_connect(dg, a, (target.cid, hit.pdef.name))[0]:
            return hit.pdef.name
        ok = [pg for pg in target.g.ports if mdl.can_connect(dg, a, (target.cid, pg.pdef.name))[0]]
        if ok:
            return min(ok, key=lambda pg: _dist(pg.pos, local) if pg.pdef.kind != "junction" else 0).pdef.name
        if hit is not None:
            return hit.pdef.name
        return target.g.ports[0].pdef.name if target.g.ports else None

    def update_connection(self, scene_pos: QPointF):
        c = self.connecting
        if c is None:
            return
        tgt = self._target_at(scene_pos)
        old = c.get("target")
        if old is not None and old is not tgt:
            old[0].target_port = None
            old[0].update()
        c["target"] = None
        end = scene_pos
        if tgt is not None:
            port = self.best_port(tgt, scene_pos)
            if port is not None:
                c["target"] = (tgt, port)
                tgt.target_port = port
                tgt.update()
                end = tgt.endpoint(port, c["item"].scenePos())
        start = c["item"].endpoint(c["port"], end)
        c["line"].setLine(QLineF(start, end))

    def finish_connection(self, scene_pos: QPointF):
        c = self.connecting
        if c is None:
            return None
        self.update_connection(scene_pos)
        target = c.get("target")
        self.cancel_connection()
        if target is None:
            return None
        tgt, port = target
        return self.editor.connect_ports((c["item"].cid, c["port"]), (tgt.cid, port))

    def cancel_connection(self):
        c = self.connecting
        if c is None:
            return
        self.connecting = None
        if c.get("target"):
            c["target"][0].target_port = None
            c["target"][0].update()
        if c["line"].scene() is self:
            self.removeItem(c["line"])

    # -- events -------------------------------------------------------------
    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton:
            self.editor.commit_moves()

    def contextMenuEvent(self, event):
        super().contextMenuEvent(event)
        if not event.isAccepted():
            self.clearSelection()
            self.editor.show_context_menu(event.screenPos(), None, event.scenePos())
            event.accept()

    def drawBackground(self, painter, rect):
        painter.fillRect(rect, QColor("#ffffff"))
        if not self.show_grid:
            return
        step = 20
        views = self.views()
        if views and views[0].transform().m11() < 0.45:
            step = 40
        painter.setPen(QPen(QColor("#d5dbe3"), 0))
        left = math.floor(rect.left() / step) * step
        top = math.floor(rect.top() / step) * step
        pts = []
        y = top
        while y < rect.bottom():
            x = left
            while x < rect.right():
                pts.append(QPointF(x, y))
                x += step
            y += step
        if len(pts) < 60000:
            painter.drawPoints(pts)


# ============================================================================
# view


class DiagramView(QGraphicsView):
    zoomChanged = Signal(float)

    def __init__(self, scene: DiagramScene, editor: "DiagramEditor"):
        super().__init__(scene)
        self.editor = editor
        self.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setRubberBandSelectionMode(Qt.IntersectsItemShape)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setViewportUpdateMode(QGraphicsView.SmartViewportUpdate)
        self.setAcceptDrops(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._pan = None
        self._space = False
        self.viewport().grabGesture(Qt.PinchGesture)

    # -- zoom ---------------------------------------------------------------
    def zoom(self) -> float:
        return self.transform().m11()

    def set_zoom(self, z: float, anchor_mouse=False):
        z = max(0.1, min(6.0, z))
        if self.zoom() <= 0:            # degenerate transform: start from scratch
            self.resetTransform()
        f = z / self.zoom()
        if not anchor_mouse:
            old = self.transformationAnchor()
            self.setTransformationAnchor(QGraphicsView.AnchorViewCenter)
            self.scale(f, f)
            self.setTransformationAnchor(old)
        else:
            self.scale(f, f)
        self.zoomChanged.emit(self.zoom())

    def zoom_by(self, factor: float, anchor_mouse=False):
        self.set_zoom(self.zoom() * factor, anchor_mouse)

    def fit(self, max_zoom=1.4):
        sc = self.scene()
        r = sc.itemsBoundingRect()
        if r.isNull() or r.width() < 1:
            self.resetTransform()
            self.centerOn(0, 0)
            self.zoomChanged.emit(1.0)
            return
        r = r.adjusted(-40, -40, 40, 40)
        vp = self.viewport().rect()
        if vp.width() < 1 or vp.height() < 1:
            return      # collapsed view (docks take all the space): a zero scale would stick
        z = min(vp.width() / r.width(), vp.height() / r.height(), max_zoom)
        self.resetTransform()
        self.scale(z, z)
        self.centerOn(r.center())
        self.zoomChanged.emit(self.zoom())

    def wheelEvent(self, event):
        if event.modifiers() & (Qt.ControlModifier | Qt.MetaModifier):
            dy = event.angleDelta().y() or event.pixelDelta().y()
            self.zoom_by(1.0015 ** dy, anchor_mouse=True)
            event.accept()
            return
        super().wheelEvent(event)

    def viewportEvent(self, event):
        t = event.type()
        if t == QEvent.NativeGesture:
            if event.gestureType() == Qt.ZoomNativeGesture:
                self.zoom_by(1.0 + event.value(), anchor_mouse=True)
                return True
        if t == QEvent.Gesture:
            g = event.gesture(Qt.PinchGesture)
            if g is not None:
                self.zoom_by(g.scaleFactor(), anchor_mouse=True)
                return True
        return super().viewportEvent(event)

    # -- pan ----------------------------------------------------------------
    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton or (self._space and event.button() == Qt.LeftButton):
            self._pan = event.position()
            self.viewport().setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._pan is not None:
            d = event.position() - self._pan
            self._pan = event.position()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - d.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - d.y()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._pan is not None:
            self._pan = None
            self.viewport().setCursor(Qt.OpenHandCursor if self._space else Qt.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            focus = self.scene().focusItem()
            if not isinstance(focus, AnnotationItem):
                self._space = True
                self.viewport().setCursor(Qt.OpenHandCursor)
                event.accept()
                return
        if event.key() == Qt.Key_Escape and self.scene().connecting:
            self.scene().cancel_connection()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat() and self._space:
            self._space = False
            self.viewport().setCursor(Qt.ArrowCursor)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self._space = False
        super().focusOutEvent(event)

    # -- drag & drop --------------------------------------------------------
    def dragEnterEvent(self, event):
        if event.mimeData().hasFormat(MIME_TYPE):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasFormat(MIME_TYPE):
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        md = event.mimeData()
        if md.hasFormat(MIME_TYPE):
            key = bytes(md.data(MIME_TYPE)).decode()
            pos = self.mapToScene(event.position().toPoint())
            self.editor.add_component(key, (pos.x(), pos.y()))
            event.acceptProposedAction()
            self.setFocus()
            return
        super().dropEvent(event)


# ============================================================================
# editor widget


class Breadcrumb(QWidget):
    """Main › Motor › ...  plus the implementation selector."""

    def __init__(self, editor: "DiagramEditor"):
        super().__init__()
        self.editor = editor
        self.setObjectName("breadcrumb")
        self.setAutoFillBackground(True)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 3, 8, 3)
        lay.setSpacing(2)
        self.crumbs = QHBoxLayout()
        self.crumbs.setSpacing(0)
        lay.addLayout(self.crumbs)
        lay.addStretch(1)
        self.impl_label = QLabel("Implementation:")
        self.impl = QComboBox()
        self.impl.setMinimumWidth(140)
        self.impl.setToolTip("Implementation of this submodel that is used for simulation")
        self.impl.activated.connect(self._impl_chosen)
        lay.addWidget(self.impl_label)
        lay.addWidget(self.impl)
        self.setStyleSheet("#breadcrumb { border-bottom: 1px solid palette(mid); }"
                           "QToolButton { border: none; padding: 2px 5px; font-weight: 600; }"
                           "QToolButton:hover { text-decoration: underline; }")

    def rebuild(self):
        while self.crumbs.count():
            it = self.crumbs.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        names = self.editor.path_names()
        for i, n in enumerate(["Main"] + names):
            b = QToolButton()
            b.setText(n)
            b.setAutoRaise(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setEnabled(i < len(names))
            b.clicked.connect(lambda _=False, lvl=i: self.editor.go_to_level(lvl))
            self.crumbs.addWidget(b)
            if i < len(names):
                sep = QLabel("›")
                sep.setStyleSheet("color: palette(mid); padding: 0 2px;")
                self.crumbs.addWidget(sep)
        sub = self.editor.current_submodel()
        self.impl.blockSignals(True)
        self.impl.clear()
        if sub is not None:
            self.impl.addItems(list(sub.implementations))
            self.impl.setCurrentText(sub.active)
        self.impl.blockSignals(False)
        self.impl.setVisible(sub is not None)
        self.impl_label.setVisible(sub is not None)

    def _impl_chosen(self, idx):
        self.editor.set_active_implementation(self.impl.itemText(idx))


class DiagramEditor(QWidget):
    """Breadcrumb bar + diagram view; owns undo/redo and all diagram edits."""

    selectionChanged = Signal()
    pathChanged = Signal()
    undoChanged = Signal()
    statusMessage = Signal(str)
    editRequested = Signal(str)        # component id: focus its parameters

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.path: list[str] = []
        self._undo: list[str] = []
        self._redo: list[str] = []
        self._restoring = False
        self._view_state: dict = {}
        self._paste_n = 0
        self._last_payload = None
        self.scene = DiagramScene(self)
        self.view = DiagramView(self.scene, self)
        self.crumb = Breadcrumb(self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.crumb)
        lay.addWidget(self.view, 1)
        self.scene.selectionChanged.connect(self._scene_selection)
        session.projectChanged.connect(self._on_changed)
        session.projectReplaced.connect(self._on_replaced)
        # causal strokes are recomputed shortly after the model stops changing
        self._causality_timer = QTimer(self)
        self._causality_timer.setSingleShot(True)
        self._causality_timer.setInterval(150)
        self._causality_timer.timeout.connect(self.update_causality)
        session.selectPath.connect(self.locate_path)
        session.aboutToEdit.connect(self.push_undo)
        self.sync()
        self.crumb.rebuild()

    def _scene_selection(self):
        if shiboken6.isValid(self) and shiboken6.isValid(self.scene):
            self.selectionChanged.emit()

    # ------------------------------------------------------------------ model
    @property
    def project(self) -> mdl.Project:
        return self.session.project

    def _resolve(self):
        """(diagram, valid path) for self.path."""
        dg = self.project.main
        ok = []
        for cid in self.path:
            c = dg.components.get(cid)
            if c is None or not c.is_submodel:
                break
            ok.append(cid)
            dg = c.active_diagram()
        return dg, ok

    def current_diagram(self) -> mdl.Diagram:
        return self._resolve()[0]

    def parent_diagram(self) -> mdl.Diagram | None:
        if not self.path:
            return None
        dg = self.project.main
        for cid in self.path[:-1]:
            dg = dg.components[cid].active_diagram()
        return dg

    def current_submodel(self) -> mdl.Component | None:
        par = self.parent_diagram()
        if par is None:
            return None
        return par.components.get(self.path[-1])

    def path_names(self) -> list[str]:
        dg = self.project.main
        out = []
        for cid in self.path:
            c = dg.components[cid]
            out.append(c.name)
            dg = c.active_diagram()
        return out

    def path_prefix(self) -> str:
        """Dotted path of the diagram shown ('' for main, 'Motor.' inside Motor)."""
        n = self.path_names()
        return ".".join(n) + "." if n else ""

    def _key(self):
        dg = self.project.main
        key = []
        for cid in self.path:
            c = dg.components[cid]
            key.append((cid, c.active))
            dg = c.active_diagram()
        return tuple(key)

    def sync(self):
        dg, ok = self._resolve()
        if ok != self.path:
            self.path = ok
            self.crumb.rebuild() if hasattr(self, "crumb") else None
            self.pathChanged.emit()
        self.scene.sync(dg, self._key())
        if any(it.kind == "bond" for it in self.scene.conn_items.values()):
            self._causality_timer.start()

    def update_causality(self):
        """Show the causal stroke of every bond in the current diagram."""
        from ..core.compiler import causal_strokes
        bonds = [it for it in self.scene.conn_items.values() if it.kind == "bond"]
        if not bonds:
            return
        dg, _ok = self._resolve()
        strokes = causal_strokes(self.project, dg, self.path_prefix())
        for it in bonds:
            new = strokes.get(it.cid)
            if new != it.stroke:
                it.stroke = new
                it.update_path()

    def _on_changed(self):
        for it in self.scene.comp_items.values():
            it.error = False
        self.sync()
        self.crumb.rebuild()

    def _on_replaced(self):
        if not self._restoring:
            self._undo.clear()
            self._redo.clear()
            self.path = []
            self._view_state.clear()
            self.scene.key = None
            self.undoChanged.emit()
        self.sync()
        self.crumb.rebuild()
        if not self._restoring:
            self.pathChanged.emit()
            self.view.fit()

    # ------------------------------------------------------------------ undo
    def push_undo(self):
        self._undo.append(self.session.snapshot())
        del self._undo[:-MAX_UNDO]
        self._redo.clear()
        self.undoChanged.emit()

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def _restore(self, snap: str):
        sel = self.selected_ids()
        self._restoring = True
        try:
            self.session.restore(snap)
        finally:
            self._restoring = False
        self.select_ids(sel)
        self.undoChanged.emit()

    def undo(self):
        if not self._undo:
            return
        self._redo.append(self.session.snapshot())
        self._restore(self._undo.pop())
        self.statusMessage.emit("Undo")

    def redo(self):
        if not self._redo:
            return
        self._undo.append(self.session.snapshot())
        self._restore(self._redo.pop())
        self.statusMessage.emit("Redo")

    def clear_undo(self):
        self._undo.clear()
        self._redo.clear()
        self.undoChanged.emit()

    # ------------------------------------------------------------------ selection
    def selected_items(self):
        return self.scene.selectedItems()

    def selected_ids(self) -> list[str]:
        return [it.cid for it in self.scene.selectedItems() if hasattr(it, "cid")]

    def selected_components(self) -> list[mdl.Component]:
        dg = self.current_diagram()
        return [dg.components[it.cid] for it in self.scene.selectedItems()
                if isinstance(it, ComponentItem) and it.cid in dg.components]

    def selected_connections(self) -> list[mdl.Connection]:
        return [it.cn for it in self.scene.selectedItems() if isinstance(it, ConnectionItem)]

    def select_ids(self, ids):
        ids = set(ids)
        self.scene.blockSignals(True)
        self.scene.clearSelection()
        for d in (self.scene.comp_items, self.scene.conn_items, self.scene.ann_items):
            for cid, it in d.items():
                if cid in ids:
                    it.setSelected(True)
        self.scene.blockSignals(False)
        self.selectionChanged.emit()

    def select_all(self):
        for it in self.scene.items():
            if it.flags() & QGraphicsItem.ItemIsSelectable:
                it.setSelected(True)

    def item(self, cid: str):
        return (self.scene.comp_items.get(cid) or self.scene.conn_items.get(cid)
                or self.scene.ann_items.get(cid))

    # ------------------------------------------------------------------ editing
    def _free_pos(self, pos):
        dg = self.current_diagram()
        x, y = pos
        for _ in range(40):
            if all(abs(c.pos[0] - x) > 20 or abs(c.pos[1] - y) > 20 for c in dg.components.values()):
                break
            x += 30
            y += 30
        return (_snap(x), _snap(y))

    def view_center(self):
        c = self.view.mapToScene(self.view.viewport().rect().center())
        return (c.x(), c.y())

    def add_component(self, type_key: str, pos=None, name: str | None = None) -> mdl.Component | None:
        if type_key != mdl.SUBMODEL:
            try:
                lib.get(type_key)
            except KeyError as err:
                self.statusMessage.emit(str(err))
                return None
        if pos is None:
            pos = self._free_pos(self.view_center())
        else:
            pos = (_snap(pos[0]), _snap(pos[1]))
        self.push_undo()
        comp = mdl.new_component(self.current_diagram(), type_key, pos, name)
        self.session.mark_changed()
        self.select_ids([comp.id])
        self.statusMessage.emit(f"Added {comp.name}")
        return comp

    def add_annotation(self, text="Text", pos=None) -> mdl.Annotation:
        if pos is None:
            pos = self.view_center()
        self.push_undo()
        ann = mdl.Annotation(text, (_snap(pos[0]), _snap(pos[1])))
        self.current_diagram().annotations.append(ann)
        self.session.mark_changed()
        self.select_ids([ann.id])
        return ann

    def connect_ports(self, a, b, points=None) -> mdl.Connection | None:
        """Connect port a=(component id, port) to b; for bonds a is the power source side."""
        dg = self.current_diagram()
        ok, msg, _swap = mdl.can_connect(dg, tuple(a), tuple(b))
        if not ok:
            self.statusMessage.emit(f"Cannot connect: {msg}")
            return None
        self.push_undo()
        try:
            cn = mdl.connect(dg, tuple(a), tuple(b), points)
        except mdl.ModelError as err:       # pragma: no cover - can_connect said ok
            self._undo.pop()
            self.statusMessage.emit(f"Cannot connect: {err}")
            return None
        self.session.mark_changed()
        kind = mdl.connection_kind(dg, cn)
        na, nb = dg.components[cn.src[0]].name, dg.components[cn.dst[0]].name
        self.statusMessage.emit(f"Connected {na}.{cn.src[1]} → {nb}.{cn.dst[1]} ({kind})")
        return cn

    def commit_moves(self):
        dg = self.current_diagram()
        moved = {}
        for cid, it in self.scene.comp_items.items():
            c = dg.components.get(cid)
            if c is None:
                continue
            p = it.pos()
            if abs(p.x() - c.pos[0]) > 0.01 or abs(p.y() - c.pos[1]) > 0.01:
                moved[cid] = (p.x(), p.y())
        amoved = {}
        for a in dg.annotations:
            it = self.scene.ann_items.get(a.id)
            if it is not None:
                p = it.pos()
                if abs(p.x() - a.pos[0]) > 0.01 or abs(p.y() - a.pos[1]) > 0.01:
                    amoved[a.id] = (p.x(), p.y())
        if not moved and not amoved:
            return
        self.push_undo()
        for cn in dg.connections:
            if cn.points and cn.src[0] in moved and cn.dst[0] in moved:
                c = dg.components[cn.src[0]]
                dx, dy = moved[cn.src[0]][0] - c.pos[0], moved[cn.src[0]][1] - c.pos[1]
                cn.points = [[p[0] + dx, p[1] + dy] for p in cn.points]
        for cid, p in moved.items():
            dg.components[cid].pos = p
        for a in dg.annotations:
            if a.id in amoved:
                a.pos = amoved[a.id]
        self.session.mark_changed()

    def delete_selected(self):
        items = self.scene.selectedItems()
        if not items:
            return
        dg = self.current_diagram()
        comp_ids = [it.cid for it in items if isinstance(it, ComponentItem)]
        conn_ids = {it.cid for it in items if isinstance(it, ConnectionItem)}
        ann_ids = {it.cid for it in items if isinstance(it, AnnotationItem)}
        self.push_undo()
        had_iface = any(dg.components[c].type in lib.INTERFACE_TYPES for c in comp_ids if c in dg.components)
        mdl.remove_components(dg, comp_ids)
        dg.connections = [c for c in dg.connections if c.id not in conn_ids]
        dg.annotations = [a for a in dg.annotations if a.id not in ann_ids]
        if had_iface:
            self._prune_parent()
        self.session.mark_changed()
        n = len(comp_ids) + len(conn_ids) + len(ann_ids)
        self.statusMessage.emit(f"Deleted {n} item{'s' if n != 1 else ''}")

    def _prune(self, dg: mdl.Diagram, comp_id: str | None = None) -> int:
        """Remove connections to ports that no longer exist."""
        def ok(end):
            if comp_id is not None and end[0] != comp_id:
                return True
            c = dg.components.get(end[0])
            return c is not None and mdl.port_def(c, end[1]) is not None
        before = len(dg.connections)
        dg.connections = [cn for cn in dg.connections if ok(cn.src) and ok(cn.dst)]
        return before - len(dg.connections)

    def _prune_parent(self):
        par, sub = self.parent_diagram(), self.current_submodel()
        if par is not None and sub is not None:
            self._prune(par, sub.id)

    # -- clipboard ----------------------------------------------------------
    def copy_payload(self) -> dict | None:
        ids = [c.id for c in self.selected_components()]
        if not ids:
            return None
        payload = mdl.copy_components(self.current_diagram(), ids)
        return payload

    def copy_selected(self) -> bool:
        payload = self.copy_payload()
        if payload is None:
            return False
        md = QMimeData()
        data = json.dumps(payload)
        md.setData(MIME_COMPONENTS, data.encode())
        md.setText(data)
        QApplication.clipboard().setMimeData(md)
        self._paste_n = 0
        self._last_payload = data
        self.statusMessage.emit(f"Copied {len(payload['components'])} component(s)")
        return True

    def cut_selected(self):
        if self.copy_selected():
            self.delete_selected()

    def _clipboard_payload(self):
        md = QApplication.clipboard().mimeData()
        if md is None:
            return None
        if md.hasFormat(MIME_COMPONENTS):
            text = bytes(md.data(MIME_COMPONENTS)).decode()
        else:
            text = md.text()
        try:
            payload = json.loads(text)
        except (ValueError, TypeError):
            return None
        if not isinstance(payload, dict) or "components" not in payload:
            return None
        return payload, text

    def paste(self):
        got = self._clipboard_payload()
        if got is None:
            self.statusMessage.emit("Nothing to paste")
            return []
        payload, text = got
        if text != self._last_payload:
            self._last_payload = text
            self._paste_n = 0
        self._paste_n += 1
        return self._paste(payload, (30 * self._paste_n, 30 * self._paste_n))

    def _paste(self, payload, offset):
        self.push_undo()
        try:
            ids = mdl.paste_components(self.current_diagram(), payload, offset)
        except Exception as err:
            self._undo.pop()
            self.statusMessage.emit(f"Cannot paste: {err}")
            return []
        self.session.mark_changed()
        self.select_ids(ids)
        return ids

    def duplicate(self):
        payload = self.copy_payload()
        if payload is None:
            return []
        return self._paste(payload, (30, 30))

    # -- transform ------------------------------------------------------------
    def rotate_selected(self, deg=90):
        comps = self.selected_components()
        if not comps:
            return
        self.push_undo()
        for c in comps:
            c.rotation = (int(c.rotation) + deg) % 360
        self.session.mark_changed()

    def flip_selected(self):
        comps = self.selected_components()
        if not comps:
            return
        self.push_undo()
        for c in comps:
            c.flip = not c.flip
        self.session.mark_changed()

    # -- names / params ---------------------------------------------------------
    def rename_component(self, comp: mdl.Component, new: str) -> bool:
        dg = self.current_diagram()
        old = comp.name
        if new.strip() == old:
            return True
        try:
            mdl.rename(dg, comp, new)        # validate first
        except mdl.ModelError as err:
            self.statusMessage.emit(f"Cannot rename: {err}")
            self.session.message.emit("warning", f"Cannot rename '{old}': {err}")
            return False
        comp.name = old
        self.push_undo()
        mdl.rename(dg, comp, new)
        if comp.type in lib.INTERFACE_TYPES:
            par, sub = self.parent_diagram(), self.current_submodel()
            if par is not None and sub is not None:
                for cn in par.connections:
                    if tuple(cn.src) == (sub.id, old):
                        cn.src = (sub.id, comp.name)
                    if tuple(cn.dst) == (sub.id, old):
                        cn.dst = (sub.id, comp.name)
                if old in sub.port_sides:
                    sub.port_sides[comp.name] = sub.port_sides.pop(old)
        self.session.mark_changed()
        return True

    def set_param(self, comp: mdl.Component, name: str, text: str) -> int:
        """Change a parameter; refresh ports and drop connections to ports that vanished.
        Returns the number of removed connections."""
        if comp.params.get(name) == text:
            return 0
        self.push_undo()
        comp.params[name] = text
        dropped = self._prune(self.current_diagram(), comp.id)
        self.session.mark_changed()
        if dropped:
            self.statusMessage.emit(f"Removed {dropped} connection(s) to ports that no longer exist")
        return dropped

    def set_note(self, comp: mdl.Component, text: str):
        if comp.note == text:
            return
        self.push_undo()
        comp.note = text
        self.session.mark_changed()

    def discretize_block(self, comp: mdl.Component, res: dict):
        """Replace a TransferFunction by a DiscreteTransferFunction (same id, name, connections)."""
        self.push_undo()
        old = f"{comp.params.get('numerator', '')}/{comp.params.get('denominator', '')}"
        comp.type = "DiscreteTransferFunction"
        params = lib.get(comp.type).default_params()
        params["numerator"] = str(res.get("num", "[1]"))
        params["denominator"] = str(res.get("den", "[1 -0.5]"))
        ts = res.get("ts")
        if ts is not None:
            params["sample_time"] = repr(float(ts)) if isinstance(ts, (int, float)) else str(ts)
        comp.params = params
        note = f"discretized from {old} ({res.get('method', '')}, Ts={ts})"
        comp.note = (comp.note + "\n" if comp.note else "") + note
        self._prune(self.current_diagram(), comp.id)
        self.session.mark_changed()
        self.statusMessage.emit(f"{comp.name} is now a discrete transfer function")

    # -- submodels --------------------------------------------------------------
    def implode_selected(self, name="Submodel") -> mdl.Component | None:
        ids = [c.id for c in self.selected_components()]
        if not ids:
            self.statusMessage.emit("Select the components to put in a submodel first")
            return None
        self.push_undo()
        try:
            sub = mdl.implode(self.current_diagram(), ids, name)
        except mdl.ModelError as err:
            self._undo.pop()
            self.statusMessage.emit(f"Cannot implode: {err}")
            return None
        sub.pos = (_snap(sub.pos[0]), _snap(sub.pos[1]))
        self.session.mark_changed()
        self.select_ids([sub.id])
        self.statusMessage.emit(f"Created submodel {sub.name} (double-click to open)")
        return sub

    def explode_selected(self) -> list[str]:
        subs = [c for c in self.selected_components() if c.is_submodel]
        if not subs:
            self.statusMessage.emit("Select a submodel to explode")
            return []
        self.push_undo()
        new = []
        try:
            for s in subs:
                new += mdl.explode(self.current_diagram(), s.id)
        except mdl.ModelError as err:
            self.statusMessage.emit(f"Cannot explode: {err}")
            self.session.message.emit("warning", f"Cannot explode: {err}")
            if not new:
                self._undo.pop()
                self.undoChanged.emit()
                return []
        self.session.mark_changed()
        self.select_ids(new)
        return new

    def enter_submodel(self, comp_id: str | None = None) -> bool:
        if comp_id is None:
            subs = [c for c in self.selected_components() if c.is_submodel]
            if not subs:
                self.statusMessage.emit("Select a submodel to open")
                return False
            comp_id = subs[0].id
        comp = self.current_diagram().components.get(comp_id)
        if comp is None or not comp.is_submodel:
            return False
        self._save_view()
        self.path = self.path + [comp_id]
        self._path_changed()
        return True

    def go_up(self) -> bool:
        if not self.path:
            return False
        child = self.path[-1]
        self._save_view()
        self.path = self.path[:-1]
        self._path_changed()
        self.select_ids([child])
        return True

    def go_to_level(self, level: int):
        if level >= len(self.path):
            return
        child = self.path[level]
        self._save_view()
        self.path = self.path[:level]
        self._path_changed()
        self.select_ids([child])

    def set_path(self, path: list[str]):
        self._save_view()
        self.path = list(path)
        self._path_changed()

    def _save_view(self):
        self._view_state[tuple(self.path)] = (self.view.transform(), self.view.mapToScene(
            self.view.viewport().rect().center()))

    def _path_changed(self):
        self.scene.clearSelection()
        self.sync()
        self.crumb.rebuild()
        st = self._view_state.get(tuple(self.path))
        if st is not None:
            self.view.setTransform(st[0])
            self.view.centerOn(st[1])
            self.view.zoomChanged.emit(self.view.zoom())
        else:
            self.view.fit()
        self.pathChanged.emit()
        self.selectionChanged.emit()

    def set_active_implementation(self, name: str):
        sub = self.current_submodel()
        if sub is None:
            return
        if self.set_implementation(sub, name):
            self.view.fit()

    def set_implementation(self, comp: mdl.Component, name: str) -> bool:
        if not comp.is_submodel or name not in comp.implementations or comp.active == name:
            return False
        self.push_undo()
        comp.active = name
        self.session.mark_changed()
        self.statusMessage.emit(f"{comp.name}: using implementation '{name}'")
        return True

    def add_implementation(self, comp: mdl.Component, name: str, activate=True) -> bool:
        """New implementation, a copy of the active one."""
        self.push_undo()
        try:
            mdl.add_implementation(comp, name)
        except mdl.ModelError as err:
            self._undo.pop()
            self.undoChanged.emit()
            self.statusMessage.emit(f"Cannot add implementation: {err}")
            return False
        if activate:
            comp.active = name.strip()
        self.session.mark_changed()
        return True

    def rename_implementation(self, comp: mdl.Component, old: str, new: str) -> bool:
        new = new.strip()
        if not new or new == old or new in comp.implementations or old not in comp.implementations:
            if new in comp.implementations and new != old:
                self.statusMessage.emit(f"Implementation '{new}' already exists")
            return False
        self.push_undo()
        comp.implementations = {(new if k == old else k): v for k, v in comp.implementations.items()}
        if comp.active == old:
            comp.active = new
        self.session.mark_changed()
        return True

    def delete_implementation(self, comp: mdl.Component, name: str) -> bool:
        if name not in comp.implementations:
            return False
        if len(comp.implementations) <= 1:
            self.statusMessage.emit("A submodel needs at least one implementation")
            return False
        self.push_undo()
        del comp.implementations[name]
        if comp.active == name:
            comp.active = next(iter(comp.implementations))
        self.session.mark_changed()
        return True

    def set_submodel_params(self, comp: mdl.Component, rows: list[dict]):
        """rows: [{'name', 'value', 'unit', 'desc'}] -> comp.params / comp.param_meta."""
        params, meta = {}, {}
        for r in rows:
            n = str(r.get("name", "")).strip()
            if not n:
                continue
            params[n] = str(r.get("value", "0")).strip() or "0"
            m = {k: str(r.get(k, "")) for k in ("unit", "desc") if str(r.get(k, ""))}
            if m:
                meta[n] = m
        if params == comp.params and meta == comp.param_meta:
            return
        self.push_undo()
        comp.params = params
        comp.param_meta = meta
        self.session.mark_changed()

    def set_port_side(self, comp: mdl.Component, port: str, side: str):
        if comp.port_sides.get(port) == side:
            return
        self.push_undo()
        comp.port_sides[port] = side
        self.session.mark_changed()

    # -- navigation to dotted paths ----------------------------------------------
    def locate_path(self, dotted: str) -> bool:
        """Show the diagram containing component ``dotted`` (e.g. 'Motor.R') and select it."""
        parts = [p for p in str(dotted).split(".") if p]
        dg = self.project.main
        ids: list[str] = []
        found = None
        for name in parts:
            c = dg.by_name(name)
            if c is None:
                break
            found = (list(ids), c)
            if c.is_submodel:
                ids.append(c.id)
                dg = c.active_diagram()
            else:
                break
        if found is None:
            return False
        path, comp = found
        if path != self.path:
            self.set_path(path)
        self.select_ids([comp.id])
        it = self.scene.comp_items.get(comp.id)
        if it is not None:
            it.error = True
            it.update()
            self.view.ensureVisible(it, 80, 80)
        return True

    # -- double click / context menu --------------------------------------------
    def item_double_clicked(self, item):
        if isinstance(item, ComponentItem):
            if item.comp.is_submodel:
                self.enter_submodel(item.cid)
            else:
                self.select_ids([item.cid])
                self.editRequested.emit(item.cid)

    def show_context_menu(self, screen_pos, item=None, scene_pos: QPointF | None = None):
        m = QMenu(self.view)
        comps = self.selected_components()
        if isinstance(item, ConnectionItem):
            if item.cn.points:
                m.addAction("Straighten", lambda: self.straighten(item.cn))
            if scene_pos is not None:
                m.addAction("Add Bend Point", lambda: item.add_bend(scene_pos))
            m.addSeparator()
            m.addAction("Delete", self.delete_selected)
        elif item is not None:
            if isinstance(item, ComponentItem) and item.comp.is_submodel:
                m.addAction("Go Into Submodel", lambda: self.enter_submodel(item.cid))
                m.addAction("Explode", self.explode_selected)
                m.addSeparator()
            if isinstance(item, AnnotationItem):
                m.addAction("Edit Text", item.start_edit)
            if comps:
                m.addAction("Rotate 90°", self.rotate_selected)
                m.addAction("Flip", self.flip_selected)
                m.addSeparator()
                m.addAction("Implode (make submodel)", self.implode_selected)
                m.addSeparator()
                m.addAction("Cut", self.cut_selected)
                m.addAction("Copy", self.copy_selected)
                m.addAction("Duplicate", self.duplicate)
            m.addAction("Delete", self.delete_selected)
        else:
            pos = (scene_pos.x(), scene_pos.y()) if scene_pos is not None else None
            m.addAction("Paste", self.paste)
            m.addAction("Add Text", lambda: self.add_annotation("Text", pos))
            m.addAction("Select All", self.select_all)
            m.addSeparator()
            m.addAction("Fit to Window", self.view.fit)
            if self.path:
                m.addAction("Go Up", self.go_up)
        m.exec(screen_pos)

    def straighten(self, cn: mdl.Connection | None = None):
        cns = [cn] if cn is not None else self.selected_connections()
        cns = [c for c in cns if c.points]
        if not cns:
            return
        self.push_undo()
        for c in cns:
            c.points = []
        self.session.mark_changed()

    # -- image export -------------------------------------------------------------
    def export_image(self, path: str, scale: float = 2.0):
        sc = self.scene
        sel = self.selected_ids()
        sc.clearSelection()
        for it in sc.comp_items.values():
            it.hover = False
        sc.show_grid = False
        rect = sc.itemsBoundingRect().adjusted(-20, -20, 20, 20)
        if rect.isNull():
            rect = QRectF(0, 0, 100, 100)
        ext = os.path.splitext(path)[1].lower()
        try:
            if ext == ".svg":
                from PySide6.QtSvg import QSvgGenerator
                gen = QSvgGenerator()
                gen.setFileName(path)
                gen.setSize(QSize(int(rect.width()), int(rect.height())))
                gen.setViewBox(QRectF(0, 0, rect.width(), rect.height()))
                gen.setTitle(os.path.basename(path))
                p = QPainter(gen)
                sc.render(p, QRectF(0, 0, rect.width(), rect.height()), rect)
                p.end()
            elif ext == ".pdf":
                from PySide6.QtCore import QMarginsF, QSizeF
                from PySide6.QtGui import QPageLayout, QPageSize, QPdfWriter
                w = QPdfWriter(path)
                w.setPageSize(QPageSize(QSizeF(rect.width(), rect.height()), QPageSize.Point))
                w.setPageMargins(QMarginsF(0, 0, 0, 0), QPageLayout.Point)
                w.setResolution(72)
                p = QPainter(w)
                sc.render(p, QRectF(p.viewport()), rect)
                p.end()
            else:
                img = QImage(int(rect.width() * scale), int(rect.height() * scale), QImage.Format_ARGB32)
                img.fill(Qt.white)
                p = QPainter(img)
                p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
                sc.render(p, QRectF(img.rect()), rect)
                p.end()
                if not img.save(path):
                    raise OSError(f"could not write {path}")
        finally:
            sc.show_grid = True
            self.select_ids(sel)
        self.statusMessage.emit(f"Exported diagram to {path}")
