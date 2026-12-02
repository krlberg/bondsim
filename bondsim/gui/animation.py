"""2D animation of the last simulation result.

Templates:

* ``cart`` -- cart + pendulum (inverted-pendulum robot): cart position [m] and
  pendulum angle [rad] variables, angle convention, pendulum length, cart width.
* ``wheel`` -- rotating wheel / shaft with a spoke marker: angle variable [rad].

The settings are stored in ``session.project.animation``.
"""
from __future__ import annotations

import copy
import math
import re

import numpy as np
from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QCompleter, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QPushButton, QSlider, QStackedWidget, QStyle, QVBoxLayout, QWidget,
)

TEMPLATES = {"cart": "Cart + pendulum", "wheel": "Rotating wheel / shaft"}
SPEEDS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
DEFAULTS = {
    "template": "cart",
    "speed": 1.0,
    "loop": True,
    "cart": {"x": "", "angle": "", "zero": "upright", "positive": "clockwise", "length": 0.5, "width": 0.3},
    "wheel": {"angle": "", "positive": "anticlockwise"},
}


def merged_settings(stored) -> dict:
    s = copy.deepcopy(DEFAULTS)
    if isinstance(stored, dict):
        for k, v in stored.items():
            if isinstance(v, dict) and isinstance(s.get(k), dict):
                s[k].update(v)
            elif k in s:
                s[k] = v
    if s["template"] not in TEMPLATES:
        s["template"] = "cart"
    return s


def _guess(names, patterns):
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for n in names:
            if rx.search(n):
                return n
    return ""


def guess_cart_x(names):
    return _guess(names, [r"(^|\.)x$", r"\.x\b", r"(^|\.)pos", r"position", r"(^|\.)q$"])


def guess_angle(names):
    return _guess(names, [r"theta", r"(^|\.)th(\.|$)", r"(^|\.)phi$", r"angle", r"\.phi", r"(^|\.)q$"])


def nice_step(span):
    if span <= 0:
        return 1.0
    raw = span / 6
    e = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if m * e >= raw:
            return m * e
    return 10 * e


class AnimationCanvas(QWidget):
    """QPainter drawing of one animation frame."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 300)
        self.result = None
        self.settings = copy.deepcopy(DEFAULTS)
        self.t = 0.0
        self.frames = 0

    def setup(self, result, settings):
        self.result = result
        self.settings = settings
        self.update()

    def set_time(self, t):
        self.t = float(t)
        self.update()

    def value(self, name):
        r = self.result
        if r is None or not name or name not in r:
            return None
        return float(np.interp(self.t, r.t, r[name]))

    # ---------------------------------------------------------------- paint
    def paintEvent(self, _ev):
        self.frames += 1
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#fbfcfe"))
        tpl = self.settings.get("template", "cart")
        if self.result is None:
            self._message(p, "No simulation result yet.\nRun a simulation first.")
        elif tpl == "wheel":
            self._paint_wheel(p)
        else:
            self._paint_cart(p)
        if self.result is not None:
            p.setPen(QColor("#222"))
            f = QFont(self.font())
            f.setPointSizeF(13)
            f.setBold(True)
            p.setFont(f)
            p.drawText(QRectF(14, 10, 300, 24), Qt.AlignLeft | Qt.AlignVCenter, f"t = {self.t:.3f} s")
        p.end()

    def _message(self, p, text):
        p.setPen(QColor("#888"))
        f = QFont(self.font())
        f.setPointSizeF(12)
        p.setFont(f)
        p.drawText(self.rect(), Qt.AlignCenter, text)

    def _readout(self, p, lines):
        f = QFont(self.font())
        f.setPointSizeF(11)
        p.setFont(f)
        p.setPen(QColor("#444"))
        for i, ln in enumerate(lines):
            p.drawText(QRectF(14, 38 + 18 * i, 420, 18), Qt.AlignLeft | Qt.AlignVCenter, ln)

    def _paint_cart(self, p):
        c = self.settings["cart"]
        r = self.result
        xname, aname = c.get("x", ""), c.get("angle", "")
        if (not xname or xname not in r) and (not aname or aname not in r):
            self._message(p, "Choose the cart-position and pendulum-angle variables.")
            return
        L = max(1e-6, float(c.get("length", 0.5) or 0.5))
        cw = max(1e-6, float(c.get("width", 0.3) or 0.3))
        x = self.value(xname) or 0.0
        th = self.value(aname) or 0.0
        wr = 0.16 * cw                      # wheel radius
        ch = 0.42 * cw                      # body height
        pivot_y = 2 * wr + ch * 0.9
        # vertical extent and scale
        top = pivot_y + 1.15 * L
        bottom = min(-0.08 * L, pivot_y - 1.15 * L)
        hw = 1.25 * L + 0.6 * cw            # half width needed around the cart
        xs = r[xname] if xname in r else np.zeros(1)
        xmin, xmax = float(np.nanmin(xs)), float(np.nanmax(xs))
        span = xmax - xmin
        view_hw = min(max(hw, span / 2 + hw), 3 * hw)
        follow = span / 2 + hw > view_hw + 1e-12
        W, H = self.width(), self.height()
        margin = 24
        s = min((W - 2 * margin) / (2 * view_hw), (H - 2 * margin - 30) / (top - bottom))
        cam = x if follow else 0.5 * (xmin + xmax)
        spare = max(0.0, (H - 2 * margin - 30) - (top - bottom) * s)
        base = H - margin - 0.5 * spare - (-bottom) * s   # screen y of the floor

        def P(wx, wy):
            return QPointF(W / 2 + (wx - cam) * s, base - wy * s)

        # floor with distance ticks
        floor_pen = QPen(QColor("#5b6270"), 2)
        p.setPen(floor_pen)
        p.drawLine(QPointF(0, base), QPointF(W, base))
        p.fillRect(QRectF(0, base + 1, W, H - base), QColor("#eef0f4"))
        step = nice_step(2 * view_hw)
        x_left = cam - W / 2 / s
        x_right = cam + W / 2 / s
        k0 = math.floor(x_left / step)
        f = QFont(self.font())
        f.setPointSizeF(9)
        p.setFont(f)
        for k in range(k0, k0 + int((x_right - x_left) / step) + 2):
            wx = k * step
            pt = P(wx, 0)
            p.setPen(QPen(QColor("#9aa0aa"), 1))
            p.drawLine(pt, QPointF(pt.x(), pt.y() + 8))
            p.setPen(QColor("#7a808a"))
            p.drawText(QRectF(pt.x() - 40, pt.y() + 9, 80, 16), Qt.AlignHCenter | Qt.AlignTop, f"{wx:g} m")
        # cart body
        body =QRectF(P(x - cw / 2, pivot_y).x(), P(0, pivot_y).y(), cw * s, ch * s)
        p.setPen(QPen(QColor("#1d3557"), 2))
        p.setBrush(QBrush(QColor("#457b9d")))
        p.drawRoundedRect(body, 0.08 * cw * s, 0.08 * cw * s)
        # wheels (rotating with the travelled distance)
        roll = -x / wr
        for wx in (x - cw * 0.3, x + cw * 0.3):
            cpt = P(wx, wr)
            rr = wr * s
            p.setPen(QPen(QColor("#111"), 2))
            p.setBrush(QBrush(QColor("#2b2d31")))
            p.drawEllipse(cpt, rr, rr)
            p.setPen(QPen(QColor("#e9ecef"), max(1.5, rr * 0.18)))
            for k in range(2):
                a = roll + k * math.pi / 2
                d = QPointF(math.cos(a) * rr * 0.8, -math.sin(a) * rr * 0.8)
                p.drawLine(cpt - d, cpt + d)
        # pendulum
        base_ang = math.pi / 2 if c.get("zero", "upright") == "upright" else -math.pi / 2
        sign = 1.0 if c.get("positive", "clockwise") == "anticlockwise" else -1.0
        phi = base_ang + sign * th
        piv = P(x, pivot_y)
        tip = P(x + L * math.cos(phi), pivot_y + L * math.sin(phi))
        p.setPen(QPen(QColor("#6c757d"), max(3.0, 0.035 * L * s), Qt.SolidLine, Qt.RoundCap))
        p.drawLine(piv, tip)
        mr = max(7.0, 0.09 * L * s)
        p.setPen(QPen(QColor("#7f1d1d"), 2))
        p.setBrush(QBrush(QColor("#d62828")))
        p.drawEllipse(tip, mr, mr)
        p.setPen(QPen(QColor("#111"), 1.5))
        p.setBrush(QBrush(QColor("#f1faee")))
        p.drawEllipse(piv, 4.5, 4.5)
        # upright reference
        p.setPen(QPen(QColor("#b0b6c0"), 1, Qt.DashLine))
        p.drawLine(piv, P(x, pivot_y + 1.1 * L))
        lines = []
        if xname in r:
            lines.append(f"cart x = {x:+.4f} m")
        if aname in r:
            lines.append(f"angle = {th:+.4f} rad ({math.degrees(th):+.1f}°)")
        if follow:
            lines.append("view follows the cart")
        self._readout(p, lines)

    def _paint_wheel(self, p):
        c = self.settings["wheel"]
        aname = c.get("angle", "")
        if not aname or aname not in self.result:
            self._message(p, "Choose the angle variable [rad].")
            return
        th = self.value(aname) or 0.0
        sign = 1.0 if c.get("positive", "anticlockwise") == "anticlockwise" else -1.0
        W, H = self.width(), self.height()
        R = 0.38 * min(W, H - 40)
        cpt = QPointF(W / 2, H / 2 + 14)
        # tyre and rim
        p.setPen(QPen(QColor("#111"), 2))
        p.setBrush(QBrush(QColor("#2b2d31")))
        p.drawEllipse(cpt, R, R)
        p.setBrush(QBrush(QColor("#ced4da")))
        p.drawEllipse(cpt, R * 0.84, R * 0.84)
        a0 = math.pi / 2 + sign * th           # 0 rad: marker points up
        p.setPen(QPen(QColor("#6c757d"), max(2.0, R * 0.03)))
        for k in range(1, 6):
            a = a0 + k * 2 * math.pi / 6
            p.drawLine(cpt, cpt + QPointF(math.cos(a) * R * 0.84, -math.sin(a) * R * 0.84))
        p.setPen(QPen(QColor("#d62828"), max(4.0, R * 0.06), Qt.SolidLine, Qt.RoundCap))
        p.drawLine(cpt, cpt + QPointF(math.cos(a0) * R * 0.92, -math.sin(a0) * R * 0.92))
        p.setPen(QPen(QColor("#111"), 1.5))
        p.setBrush(QBrush(QColor("#495057")))
        p.drawEllipse(cpt, R * 0.1, R * 0.1)
        # fixed reference mark at the top
        p.setPen(QPen(QColor("#1d3557"), 3))
        path = QPainterPath()
        path.moveTo(cpt + QPointF(0, -R - 4))
        path.lineTo(cpt + QPointF(-8, -R - 18))
        path.lineTo(cpt + QPointF(8, -R - 18))
        path.closeSubpath()
        p.setBrush(QBrush(QColor("#1d3557")))
        p.drawPath(path)
        self._readout(p, [f"angle = {th:+.4f} rad ({math.degrees(th):+.1f}°, {th / (2 * math.pi):+.3f} turns)"])


class AnimationWindow(QMainWindow):
    """Play back the last simulation result as a simple 2D animation."""

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.setWindowTitle("Animation — Bondsim")
        self.resize(1000, 680)
        self.settings = merged_settings(session.project.animation)
        self.result = None
        self.t = 0.0
        self.playing = False
        self.canvas = AnimationCanvas()
        # ---------------------------------------------------------- controls
        self.template = QComboBox()
        for k, v in TEMPLATES.items():
            self.template.addItem(v, k)
        self.stack = QStackedWidget()
        # cart page
        self.cart_x = self._var_combo()
        self.cart_angle = self._var_combo()
        self.cart_zero = QComboBox()
        self.cart_zero.addItem("upright", "upright")
        self.cart_zero.addItem("hanging down", "down")
        self.cart_pos = QComboBox()
        self.cart_pos.addItem("clockwise", "clockwise")
        self.cart_pos.addItem("anticlockwise", "anticlockwise")
        self.cart_len = QLineEdit()
        self.cart_w = QLineEdit()
        cp = QWidget()
        fc = QFormLayout(cp)
        fc.setContentsMargins(0, 0, 0, 0)
        fc.addRow("Cart position [m]", self.cart_x)
        fc.addRow("Pendulum angle [rad]", self.cart_angle)
        fc.addRow("Angle 0 =", self.cart_zero)
        fc.addRow("Positive angle", self.cart_pos)
        fc.addRow("Pendulum length [m]", self.cart_len)
        fc.addRow("Cart width [m]", self.cart_w)
        # wheel page
        self.wheel_angle = self._var_combo()
        self.wheel_pos = QComboBox()
        self.wheel_pos.addItem("anticlockwise", "anticlockwise")
        self.wheel_pos.addItem("clockwise", "clockwise")
        wp = QWidget()
        fw = QFormLayout(wp)
        fw.setContentsMargins(0, 0, 0, 0)
        fw.addRow("Angle [rad]", self.wheel_angle)
        fw.addRow("Positive angle", self.wheel_pos)
        note = QLabel("0 rad: the red spoke points up.")
        note.setStyleSheet("color:#666;")
        fw.addRow("", note)
        self.stack.addWidget(cp)
        self.stack.addWidget(wp)
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.addWidget(QLabel("Template"))
        sl.addWidget(self.template)
        sl.addSpacing(8)
        sl.addWidget(self.stack)
        sl.addStretch(1)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color:#666;")
        sl.addWidget(self.info)
        side.setFixedWidth(330)
        # playback bar
        st = self.style()
        self.play_btn = QPushButton()
        self.play_btn.setIcon(st.standardIcon(QStyle.SP_MediaPlay))
        self.play_btn.setToolTip("Play / pause (space)")
        self.play_btn.setShortcut(Qt.Key_Space)
        self.play_btn.clicked.connect(self.toggle_play)
        rew = QPushButton()
        rew.setIcon(st.standardIcon(QStyle.SP_MediaSkipBackward))
        rew.setToolTip("Back to start")
        rew.clicked.connect(lambda: self.set_time(self.t0()))
        self.speed = QComboBox()
        for v in SPEEDS:
            self.speed.addItem(f"{v:g}×", v)
        self.loop = QCheckBox("Loop")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self._slider_moved)
        self.time_label = QLabel("t = 0 s")
        self.time_label.setMinimumWidth(130)
        bar = QHBoxLayout()
        bar.addWidget(rew)
        bar.addWidget(self.play_btn)
        bar.addWidget(self.slider, 1)
        bar.addWidget(self.time_label)
        bar.addWidget(QLabel("Speed"))
        bar.addWidget(self.speed)
        bar.addWidget(self.loop)
        main = QWidget()
        ml = QVBoxLayout(main)
        top = QHBoxLayout()
        top.addWidget(side)
        top.addWidget(self.canvas, 1)
        ml.addLayout(top, 1)
        ml.addLayout(bar)
        self.setCentralWidget(main)
        # timer
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        self.clock = QElapsedTimer()
        # wiring
        self._loading = False
        self.template.currentIndexChanged.connect(self._controls_changed)
        for w in (self.cart_zero, self.cart_pos, self.wheel_pos, self.speed):
            w.currentIndexChanged.connect(self._controls_changed)
        for w in (self.cart_x, self.cart_angle, self.wheel_angle):
            w.currentTextChanged.connect(self._controls_changed)
        for w in (self.cart_len, self.cart_w):
            w.editingFinished.connect(self._controls_changed)
        self.loop.toggled.connect(self._controls_changed)
        session.resultsChanged.connect(self.reload_result)
        session.projectReplaced.connect(self._project_replaced)
        self._load_controls()
        self.reload_result()

    @staticmethod
    def _var_combo():
        c = QComboBox()
        c.setEditable(True)
        c.setInsertPolicy(QComboBox.NoInsert)
        c.setMaxVisibleItems(25)
        c.setMinimumContentsLength(14)
        return c

    # ---------------------------------------------------------------- settings
    def _load_controls(self):
        self._loading = True
        s = self.settings
        self.template.setCurrentIndex(max(0, self.template.findData(s["template"])))
        self.stack.setCurrentIndex(0 if s["template"] == "cart" else 1)
        c, w = s["cart"], s["wheel"]
        self.cart_x.setCurrentText(c.get("x", ""))
        self.cart_angle.setCurrentText(c.get("angle", ""))
        self.cart_zero.setCurrentIndex(max(0, self.cart_zero.findData(c.get("zero"))))
        self.cart_pos.setCurrentIndex(max(0, self.cart_pos.findData(c.get("positive"))))
        self.cart_len.setText(f"{float(c.get('length', 0.5)):g}")
        self.cart_w.setText(f"{float(c.get('width', 0.3)):g}")
        self.wheel_angle.setCurrentText(w.get("angle", ""))
        self.wheel_pos.setCurrentIndex(max(0, self.wheel_pos.findData(w.get("positive"))))
        sp = float(s.get("speed", 1.0))
        self.speed.setCurrentIndex(int(np.argmin([abs(v - sp) for v in SPEEDS])))
        self.loop.setChecked(bool(s.get("loop", True)))
        self._loading = False

    def _controls_changed(self, *_):
        if self._loading:
            return
        s = self.settings
        s["template"] = self.template.currentData()
        self.stack.setCurrentIndex(0 if s["template"] == "cart" else 1)

        def num(edit, old):
            try:
                v = float(edit.text().replace(",", "."))
                return v if v > 0 else old
            except ValueError:
                return old
        c = s["cart"]
        c.update({"x": self.cart_x.currentText().strip(), "angle": self.cart_angle.currentText().strip(),
                  "zero": self.cart_zero.currentData(), "positive": self.cart_pos.currentData(),
                  "length": num(self.cart_len, c.get("length", 0.5)),
                  "width": num(self.cart_w, c.get("width", 0.3))})
        s["wheel"].update({"angle": self.wheel_angle.currentText().strip(),
                           "positive": self.wheel_pos.currentData()})
        s["speed"] = float(self.speed.currentData() or 1.0)
        s["loop"] = self.loop.isChecked()
        self.session.project.animation = copy.deepcopy(s)
        self.session.mark_dirty()
        self.canvas.setup(self.result, self.settings)

    def set_settings(self, **values):
        """Programmatic configuration, e.g. set_settings(template='cart', cart={'x': ...})."""
        for k, v in values.items():
            if isinstance(v, dict) and isinstance(self.settings.get(k), dict):
                self.settings[k].update(v)
            else:
                self.settings[k] = v
        self._load_controls()
        self._controls_changed()

    def _project_replaced(self):
        self.pause()
        self.settings = merged_settings(self.session.project.animation)
        self._load_controls()
        self.reload_result()

    # ---------------------------------------------------------------- result
    def reload_result(self):
        self.result = self.session.last_result
        names = list(self.result.names) if self.result is not None else []
        self._loading = True
        for combo in (self.cart_x, self.cart_angle, self.wheel_angle):
            cur = combo.currentText()
            combo.clear()
            combo.addItems(names)
            comp = QCompleter(names, combo)
            comp.setFilterMode(Qt.MatchContains)
            comp.setCaseSensitivity(Qt.CaseInsensitive)
            combo.setCompleter(comp)
            combo.setCurrentText(cur)
        self._loading = False
        if names:
            c, w = self.settings["cart"], self.settings["wheel"]
            if not c.get("x") or c["x"] not in names:
                c["x"] = c.get("x") if c.get("x") in names else guess_cart_x(names)
            if not c.get("angle") or c["angle"] not in names:
                c["angle"] = guess_angle(names)
            if not w.get("angle") or w["angle"] not in names:
                w["angle"] = guess_angle(names)
            self._load_controls()
        self.canvas.setup(self.result, self.settings)
        if self.result is not None:
            self.info.setText(f"Showing {self.result.label or 'last run'}: "
                              f"{self.result.t[0]:g} … {self.result.t[-1]:g} s")
            self.set_time(min(max(self.t, self.t0()), self.t1()))
        else:
            self.info.setText("Run a simulation to animate it.")
            self.set_time(0.0)

    def t0(self):
        return float(self.result.t[0]) if self.result is not None and len(self.result.t) else 0.0

    def t1(self):
        return float(self.result.t[-1]) if self.result is not None and len(self.result.t) else 1.0

    # ---------------------------------------------------------------- playback
    def set_time(self, t):
        self.t = float(t)
        self.canvas.set_time(self.t)
        span = self.t1() - self.t0()
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(1000 * (self.t - self.t0()) / span)) if span > 0 else 0)
        self.slider.blockSignals(False)
        self.time_label.setText(f"t = {self.t:.3f} s")

    def _slider_moved(self, v):
        self.set_time(self.t0() + (self.t1() - self.t0()) * v / 1000)

    def play(self):
        if self.result is None:
            return
        if self.t >= self.t1() - 1e-12:
            self.set_time(self.t0())
        self.playing = True
        self.clock.start()
        self.timer.start()
        self.play_btn.setIcon(self.style().standardIcon(QStyle.SP_MediaPause))

    def pause(self):
        self.playing = False
        self.timer.stop()
        self.play_btn.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))

    def toggle_play(self):
        self.pause() if self.playing else self.play()

    def _tick(self):
        dt = self.clock.restart() / 1000.0
        t = self.t + dt * float(self.speed.currentData() or 1.0)
        if t > self.t1():
            if self.loop.isChecked():
                t = self.t0() + (t - self.t1()) % max(1e-9, self.t1() - self.t0())
            else:
                t = self.t1()
                self.pause()
        self.set_time(t)

    def closeEvent(self, ev):
        self.pause()
        super().closeEvent(ev)
