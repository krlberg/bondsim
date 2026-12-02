"""Headless tests of the main window and diagram editor (QT_QPA_PLATFORM=offscreen)."""
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("BONDSIM_SETTINGS", os.path.join(tempfile.mkdtemp(), "bondsim-test.ini"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from bondsim.core import model as mdl  # noqa: E402
from bondsim.core.simulator import simulate  # noqa: E402


@pytest.fixture(scope="session")
def app():
    a = QApplication.instance() or QApplication([])
    yield a


@pytest.fixture
def win(app):
    from bondsim.gui.mainwindow import MainWindow
    w = MainWindow()
    w.ask_save = lambda: "discard"
    w.show()
    app.processEvents()
    yield w
    w.session.dirty = False
    w.close()
    w.deleteLater()
    app.processEvents()


# ----------------------------------------------------------------------------
# helpers that use the editor API (the same calls the mouse handlers make)


def place(ed, spec):
    ids = {}
    for name, (typ, pos, params) in spec.items():
        c = ed.add_component(typ, pos, name)
        assert c is not None and c.name == name
        for k, v in (params or {}).items():
            ed.set_param(c, k, str(v))
        ids[name] = c.id
    return ids


def wire(ed, ids, conns):
    out = []
    for item in conns:
        a, b = item[0], item[1]
        an, ap = a.split(".")
        bn, bp = b.split(".")
        cn = ed.connect_ports((ids[an], ap), (ids[bn], bp), item[2] if len(item) > 2 else None)
        assert cn is not None, (a, b)
        out.append(cn)
    return out


def drag_connect(ed, src_id, src_port, dst_id, dst_port=None, at=None):
    """Simulate the mouse: press on a port, move, release on the target."""
    sc = ed.scene
    src = sc.comp_items[src_id]
    dst = sc.comp_items[dst_id]
    sc.start_connection(src, src_port, src.port_scene_pos(src_port))
    if at is None:
        at = dst.port_scene_pos(dst_port) if dst_port else dst.scenePos()
    sc.update_connection(at)
    return sc.finish_connection(at)


def dc_motor(ed):
    ids = place(ed, {
        "V": ("VoltageSource", (0, 100), {"V": 12}),
        "R": ("Resistor", (90, 40), {"R": 2}),
        "L": ("Inductor", (190, 40), {"L": 0.16}),
        "M": ("DCMotor", (290, 100), {"k": 0.6}),
        "G": ("Ground", (150, 210), {}),
        "J": ("Inertia", (400, 100), {"J": 0.1}),
        "b": ("RotationalDamper", (510, 100), {"d": 0.1}),
        "w": ("RotVelocitySensor", (510, 190), {}),
    })
    wire(ed, ids, [("V.p", "R.p", [[0, 40]]), ("R.n", "L.p"), ("L.n", "M.p", [[290, 40]]),
                   ("M.n", "G.p"), ("V.n", "G.p"), ("M.shaft", "J.a"), ("J.b", "b.a"), ("J.b", "w.a")])
    return ids


def feedback(ed):
    ids = place(ed, {
        "ref": ("Step", (0, 0), {}),
        "err": ("Sum", (100, 0), {"signs": "+-"}),
        "C": ("PID", (200, 0), {"Kp": 4, "Ki": 0}),
        "P": ("TransferFunction", (330, 0), {"numerator": "[1]", "denominator": "[1 2 0]"}),
    })
    wire(ed, ids, [("ref.output", "err.input1"), ("err.output", "C.error"), ("C.output", "P.input"),
                   ("P.output", "err.input2", [[430, 0], [430, 90], [100, 90]])])
    return ids


def run(session, t_end=2.0):
    return simulate(session.compile(), {"t_end": t_end})


# ----------------------------------------------------------------------------
# tests


def test_window_basics(win):
    assert win.width() >= 1200 and win.height() >= 800
    titles = [a.text().replace("&", "") for a in win.menuBar().actions()]
    for m in ("File", "Edit", "Model", "Tools", "Help"):
        assert m in titles
    assert "Untitled" in win.windowTitle()
    assert win.a_undo.shortcut().toString()
    assert win.a_sim.shortcut().toString() == "Ctrl+R"


def test_iconic_dc_motor_builds_and_simulates(win):
    ed = win.editor
    ids = dc_motor(ed)
    assert len(ed.scene.comp_items) == 8 and len(ed.scene.conn_items) == 8
    assert win.check_model()
    r = run(win.session, 6)
    k, R, b, V = 0.6, 2.0, 0.1, 12.0
    assert abs(r["w.omega"][-1] - k * V / (k * k + R * b)) < 1e-2
    # terminal links are drawn in the domain colour, bonds/signals not involved
    kinds = {it.kind for it in ed.scene.conn_items.values()}
    assert kinds == {"term"}
    assert ed.scene.comp_items[ids["M"]].g.port("shaft").pdef.domain == "rotation"


def test_bondgraph_by_mouse_drag_direction(win):
    ed = win.editor
    ids = place(ed, {"Se": ("Se", (0, 0), {"effort": 10}), "J": ("One", (100, 0), {}),
                     "R": ("R", (100, -80), {"r": 5}), "I": ("I", (200, 0), {"i": 1})})
    # drag from the source to the junction: bond Se -> J, power in drag direction
    cn = drag_connect(ed, ids["Se"], "p", ids["J"])
    assert cn is not None and cn.src == (ids["Se"], "p") and cn.dst == (ids["J"], "p")
    # drag from the junction rim onto the R body (not exactly on the port)
    jit = ed.scene.comp_items[ids["J"]]
    port = jit.port_at(QPointF(jit.g.radius - 1, 0))
    assert port is not None and port.pdef.kind == "junction"
    cn2 = drag_connect(ed, ids["J"], "p", ids["R"], at=ed.scene.comp_items[ids["R"]].scenePos())
    assert cn2.src[0] == ids["J"] and cn2.dst == (ids["R"], "p")
    drag_connect(ed, ids["J"], "p", ids["I"])
    item = ed.scene.conn_items[cn2.id]
    assert item.kind == "bond" and item._head.size() == 2          # half arrow
    r = run(win.session, 3)
    # Se=10 on R=5 and I=1 at a 1-junction: f = 2 (1 - exp(-5 t))
    assert abs(r["I.f"][-1] - 2 * (1 - np.exp(-15))) < 1e-4
    assert win.check_model()


def test_signal_drag_from_input_is_swapped_and_errors_reported(win):
    ed = win.editor
    ids = place(ed, {"c": ("Constant", (0, 0), {}), "g": ("Gain", (100, 0), {"K": 3}),
                     "R": ("R", (100, 100), {})})
    cn = drag_connect(ed, ids["g"], "input", ids["c"])
    assert cn is not None and cn.src == (ids["c"], "output") and cn.dst == (ids["g"], "input")
    msgs = []
    ed.statusMessage.connect(msgs.append)
    assert ed.connect_ports((ids["c"], "output"), (ids["g"], "input")) is None
    assert any("already connected" in m for m in msgs)
    assert ed.connect_ports((ids["c"], "output"), (ids["R"], "p")) is None
    assert any("Cannot connect" in m for m in msgs)
    assert len(ed.current_diagram().connections) == 1


def test_undo_redo_and_moves(win):
    ed = win.editor
    ids = place(ed, {"c": ("Constant", (0, 0), {}), "g": ("Gain", (100, 0), {})})
    ed.connect_ports((ids["c"], "output"), (ids["g"], "input"))
    dg = ed.current_diagram
    assert len(dg().connections) == 1
    ed.undo()
    assert len(dg().connections) == 0 and len(dg().components) == 2
    ed.redo()
    assert len(dg().connections) == 1
    # move by "dragging" the item, released -> one undo step
    it = ed.scene.comp_items[ids["g"]]
    it.setPos(QPointF(150, 40))
    n = len(ed._undo)
    ed.commit_moves()
    assert len(ed._undo) == n + 1
    assert dg().components[ids["g"]].pos == (150, 40)
    # connections follow
    ci = next(iter(ed.scene.conn_items.values()))
    assert abs(ci._pts[-1].y() - 40) < 1e-6
    ed.undo()
    assert dg().components[ids["g"]].pos == (100, 0)
    assert ed.scene.comp_items[ids["g"]].pos() == QPointF(100, 0)
    # parameter edits are undoable
    ed.set_param(dg().components[ids["g"]], "K", "7")
    ed.undo()
    assert dg().components[ids["g"]].params["K"] == "1"
    assert win.a_redo.isEnabled()


def test_copy_paste_duplicate_delete(win, app):
    ed = win.editor
    ids = place(ed, {"c": ("Constant", (0, 0), {}), "g": ("Gain", (100, 0), {"K": 2})})
    ed.connect_ports((ids["c"], "output"), (ids["g"], "input"))
    ed.select_ids(ids.values())
    assert ed.copy_selected()
    assert "components" in QApplication.clipboard().text()
    new = ed.paste()
    dg = ed.current_diagram()
    assert len(new) == 2 and len(dg.components) == 4 and len(dg.connections) == 2
    names = sorted(c.name for c in dg.components.values())
    assert len(set(names)) == 4
    assert set(ed.selected_ids()) == set(new)
    dup = ed.duplicate()
    assert len(dup) == 2 and len(dg.components) == 6
    ed.select_ids(dup)
    ed.delete_selected()
    assert len(dg.components) == 4 and len(dg.connections) == 2
    ed.select_ids([ids["c"]])
    ed.cut_selected()
    assert len(dg.components) == 3 and len(dg.connections) == 1


def test_rotate_flip_and_ports(win):
    ed = win.editor
    ids = place(ed, {"R": ("Resistor", (0, 0), {})})
    it = ed.scene.comp_items[ids["R"]]
    assert it.g.port("p").pos.x() < 0 and it.g.port("p").side == "left"
    ed.select_ids([ids["R"]])
    ed.rotate_selected()
    it = ed.scene.comp_items[ids["R"]]
    assert ed.current_diagram().components[ids["R"]].rotation == 90
    assert it.g.port("p").side == "top" and it.g.port("p").pos.y() < 0
    ed.flip_selected()
    assert ed.current_diagram().components[ids["R"]].flip is True
    assert it.g.port("p").side == "bottom"


def test_port_refresh_after_param_change(win):
    ed = win.editor
    ids = place(ed, {"a": ("Constant", (0, 0), {}), "b": ("Constant", (0, 60), {}),
                     "s": ("Sum", (100, 0), {"signs": "+-"}), "E": ("EquationBlock", (200, 0), {})})
    ed.connect_ports((ids["a"], "output"), (ids["s"], "input1"))
    ed.connect_ports((ids["b"], "output"), (ids["s"], "input2"))
    ed.connect_ports((ids["s"], "output"), (ids["E"], "input"))
    dg = ed.current_diagram()
    s = dg.components[ids["s"]]
    assert len(ed.scene.comp_items[ids["s"]].g.ports) == 3
    dropped = ed.set_param(s, "signs", "+")
    assert dropped == 1 and len(dg.connections) == 2
    assert len(ed.scene.comp_items[ids["s"]].g.ports) == 2
    ed.set_param(s, "signs", "++-")
    assert [p.name for p in ed.scene.comp_items[ids["s"]].g.ports if p.pdef.kind == "in"] == \
        ["input1", "input2", "input3"]
    E = dg.components[ids["E"]]
    ed.set_param(E, "inputs", "u, v")
    assert {p.name for p in mdl.port_defs(E)} == {"u", "v", "output"}
    assert not any(c.dst[0] == ids["E"] for c in dg.connections)


def test_implode_enter_implementations_and_go_up(win):
    ed = win.editor
    ids = feedback(ed)
    r0 = run(win.session)
    ed.select_ids([ids["C"], ids["P"]])
    sub = ed.implode_selected("Loop")
    assert sub is not None and sub.is_submodel
    r1 = run(win.session)
    np.testing.assert_allclose(r1["Loop.P.output"], r0["P.output"], atol=1e-9)
    assert ed.enter_submodel(sub.id)
    assert ed.path == [sub.id] and ed.path_names() == ["Loop"]
    assert ed.crumb.impl.isVisible() or not win.isVisible()
    assert {it.comp.name for it in ed.scene.comp_items.values()} >= {"C", "P"}
    # second implementation with a different gain, made the active one
    assert ed.add_implementation(sub, "fast")
    assert sub.active == "fast" and set(sub.implementations) == {"default", "fast"}
    assert ed.crumb.impl.count() == 2
    inner_c = ed.current_diagram().by_name("C")
    ed.set_param(inner_c, "Kp", "20")
    r2 = run(win.session)
    assert np.max(np.abs(r2["Loop.P.output"] - r1["Loop.P.output"])) > 1e-3
    # switch back through the breadcrumb combo handler
    ed.set_active_implementation("default")
    assert sub.active == "default"
    assert ed.current_diagram().by_name("C").params["Kp"] == "4"
    r3 = run(win.session)
    np.testing.assert_allclose(r3["Loop.P.output"], r1["Loop.P.output"], atol=1e-9)
    assert ed.go_up() and ed.path == []
    assert ed.selected_ids() == [sub.id]
    # navigate by dotted path (as from an error message)
    assert ed.locate_path("Loop.C")
    assert ed.path == [sub.id] and ed.selected_ids() == [ed.current_diagram().by_name("C").id]
    ed.go_to_level(0)
    assert ed.path == []
    # rename / delete implementations, explode back
    assert ed.rename_implementation(sub, "fast", "aggressive")
    assert "aggressive" in sub.implementations
    assert ed.delete_implementation(sub, "aggressive")
    ed.select_ids([sub.id])
    new = ed.explode_selected()
    assert len(new) == 2
    assert {c.name for c in ed.current_diagram().components.values()} == {"ref", "err", "C", "P"}
    r4 = run(win.session)
    np.testing.assert_allclose(r4["P.output"], r0["P.output"], atol=1e-9)


def test_rename_interface_port_updates_parent(win):
    ed = win.editor
    sub = ed.add_component(mdl.SUBMODEL, (100, 0), "Plant")
    src = ed.add_component("Step", (0, 0), "u")
    ed.enter_submodel(sub.id)
    pin = ed.add_component("SignalInPort", (0, 0), "inp")
    g = ed.add_component("Gain", (100, 0), "g")
    pout = ed.add_component("SignalOutPort", (200, 0), "out")
    ed.connect_ports((pin.id, "output"), (g.id, "input"))
    ed.connect_ports((g.id, "output"), (pout.id, "input"))
    assert [p.name for p in mdl.submodel_ports(sub)] == ["inp", "out"]
    ed.go_up()
    it = ed.scene.comp_items[sub.id]
    assert {p.name for p in it.g.ports} == {"inp", "out"}
    cn = drag_connect(ed, src.id, "output", sub.id, "inp")
    assert cn is not None and cn.dst == (sub.id, "inp")
    ed.enter_submodel(sub.id)
    assert ed.rename_component(ed.current_diagram().components[pin.id], "u_in")
    ed.go_up()
    assert ed.current_diagram().connections[0].dst == (sub.id, "u_in")
    r = run(win.session, 1)
    assert abs(r["Plant.g.output"][-1] - 1.0) < 1e-9
    # deleting the port inside removes the outer connection
    ed.enter_submodel(sub.id)
    ed.select_ids([pin.id])
    ed.delete_selected()
    ed.go_up()
    assert ed.current_diagram().connections == []


def test_submodel_parameters_via_editor(win):
    ed = win.editor
    sub = ed.add_component(mdl.SUBMODEL, (0, 0), "S")
    ed.set_submodel_params(sub, [{"name": "k", "value": "2", "unit": "N/m", "desc": "stiffness"},
                                 {"name": "", "value": "9"}])
    assert sub.params == {"k": "2"} and sub.param_meta == {"k": {"unit": "N/m", "desc": "stiffness"}}
    ed.select_ids([sub.id])
    panel = win.properties
    panel.rebuild()
    assert panel.sub_table.rowCount() == 1
    panel.sub_table.item(0, 1).setText("5")
    assert sub.params["k"] == "5"
    ed.undo()
    assert ed.current_diagram().components[sub.id].params["k"] == "2"


def test_properties_panel_edits(win, app):
    ed = win.editor
    ids = place(ed, {"c": ("Constant", (0, 0), {}), "g": ("Gain", (100, 0), {})})
    ed.select_ids([ids["g"]])
    panel = win.properties
    app.processEvents()
    assert "K" in panel.param_editors
    w = panel.param_editors["K"]
    w.setText("2*pi")
    w.editingFinished.emit()
    g = ed.current_diagram().components[ids["g"]]
    assert g.params["K"] == "2*pi"
    panel.name_edit.setText("amp")
    panel.name_edit.editingFinished.emit()
    assert g.name == "amp"
    panel.name_edit.setText("1bad")
    panel.name_edit.editingFinished.emit()
    assert g.name == "amp"
    # choice parameter
    wv = ed.add_component("WaveGenerator", (0, 100), "wave")
    ed.select_ids([wv.id])
    app.processEvents()
    cb = panel.param_editors["shape"]
    cb.setCurrentText("sine")
    cb.activated.emit(cb.currentIndex())
    assert wv.params["shape"] == "sine"
    # code parameter of an equation block
    eb = ed.add_component("EquationBlock", (0, 200), "eqb")
    ed.select_ids([eb.id])
    app.processEvents()
    assert "code" in panel.param_editors


def test_discretize_replaces_block(win):
    ed = win.editor
    ids = feedback(ed)
    P = ed.current_diagram().components[ids["P"]]
    ed.discretize_block(P, {"num": "[0.001 0.001]", "den": "[1 -1.98 0.98]", "ts": 0.01, "method": "tustin"})
    assert P.type == "DiscreteTransferFunction" and P.id == ids["P"] and P.name == "P"
    assert P.params["sample_time"] == "0.01"
    assert len(ed.current_diagram().connections) == 4
    assert win.check_model()


def test_messages_click_locates_component(win):
    ed = win.editor
    ids = feedback(ed)
    ed.select_ids([ids["C"], ids["P"]])
    ed.implode_selected("Ctl")
    win.messages.add("error", "Ctl.P: something is wrong")
    win.messages._clicked(win.messages.item(win.messages.count() - 1))
    assert ed.path_names() == ["Ctl"]
    assert ed.scene.comp_items[ed.selected_ids()[0]].comp.name == "P"
    ed.go_up()
    # session.selectPath does the same
    win.session.selectPath.emit("ref")
    assert ed.path == [] and ed.selected_ids() == [ids["ref"]]


def test_compile_error_reported(win):
    ed = win.editor
    place(ed, {"V": ("VoltageSource", (0, 0), {}), "R": ("Resistor", (100, 0), {})})
    assert not win.check_model()
    texts = [win.messages.item(i).text() for i in range(win.messages.count())]
    assert any("Ground" in t for t in texts)


def test_save_load_roundtrip_and_title(win, app, tmp_path):
    ed = win.editor
    dc_motor(ed)
    ed.add_annotation("DC motor", (0, -60))
    cn = ed.current_diagram().connections[1]
    item = ed.scene.conn_items[cn.id]
    item.add_bend(QPointF(140, 30))
    assert len(cn.points) == 1
    assert win.session.dirty and "[*]" in win.windowTitle()
    path = str(tmp_path / "motor")
    assert win.save_as(path)
    assert os.path.exists(path + ".bsim") and not win.session.dirty
    assert "motor.bsim" in win.windowTitle()
    before = win.session.project.to_json()
    from bondsim.gui.mainwindow import MainWindow
    w2 = MainWindow(path=path + ".bsim")
    try:
        assert w2.session.project.to_json() == before
        assert len(w2.editor.scene.comp_items) == 8
        assert len(w2.editor.scene.ann_items) == 1
        assert path + ".bsim" in w2.recent_files()[0]
        assert w2.check_model()
    finally:
        w2.session.dirty = False
        w2.close()


def test_new_asks_to_save(win):
    ed = win.editor
    ed.add_component("Constant", (0, 0))
    asked = []
    win.ask_save = lambda: asked.append(1) or "cancel"
    win.new_file()
    assert asked and len(ed.current_diagram().components) == 1
    win.ask_save = lambda: "discard"
    win.new_file()
    assert len(ed.current_diagram().components) == 0 and not ed.can_undo()


def test_bend_points_and_straighten(win):
    ed = win.editor
    ids = place(ed, {"c": ("Constant", (0, 0), {}), "g": ("Gain", (200, 100), {})})
    cn = ed.connect_ports((ids["c"], "output"), (ids["g"], "input"), [[100, 0], [100, 100]])
    assert len(ed.scene.conn_items[cn.id]._pts) == 4
    ed.scene.conn_items[cn.id].add_bend(QPointF(150, 100))
    assert cn.points == [[100, 0], [100, 100], [150, 100]]
    # moving both ends moves the bend points too
    ed.select_ids(ids.values())
    for cid in ids.values():
        it = ed.scene.comp_items[cid]
        it.setPos(it.pos() + QPointF(10, 20))
    ed.commit_moves()
    cn = ed.current_diagram().connections[0]
    assert cn.points[0] == [110, 20]
    ed.straighten(cn)
    assert ed.current_diagram().connections[0].points == []


def test_annotations(win):
    ed = win.editor
    ann = ed.add_annotation("hello", (10, 10))
    it = ed.scene.ann_items[ann.id]
    it.start_edit()
    it.setPlainText("changed")
    it.finish_edit()
    assert ed.current_diagram().annotations[0].text == "changed"
    ed.undo()
    assert ed.current_diagram().annotations[0].text == "hello"


def test_library_panel(win):
    from bondsim.core import library as lib
    panel = win.library
    keys = [it.data(0, Qt.UserRole + 1) for it in panel.type_items()]
    assert set(keys) == set(lib.REGISTRY) | {mdl.SUBMODEL}
    panel.search.setText("motor")
    vis = [it.data(0, Qt.UserRole + 1) for it in panel.type_items() if not it.isHidden()]
    assert "DCMotor" in vis and "Gain" not in vis
    panel.search.setText("")
    item = next(it for it in panel.type_items() if it.data(0, Qt.UserRole + 1) == "Integrator")
    panel.tree.itemDoubleClicked.emit(item, 0)
    assert any(c.type == "Integrator" for c in win.editor.current_diagram().components.values())
    assert item.toolTip(0)


def test_export_image_formats(win, tmp_path):
    feedback(win.editor)
    for ext in ("png", "svg", "pdf"):
        p = str(tmp_path / f"d.{ext}")
        win.export_image(p)
        assert os.path.getsize(p) > 500


def test_dialogs(win, app):
    from bondsim.gui.dialogs import EquationsDialog, GlobalsDialog, ParametersDialog, QuickGuideDialog
    ed = win.editor
    feedback(ed)
    win.session.project.globals = [{"name": "gain", "value": "4", "unit": "", "desc": ""}]
    C = ed.current_diagram().by_name("C")
    ed.set_param(C, "Kp", "gain")
    cm = win.session.compile()
    d = EquationsDialog(cm)
    assert "C" in d.text.toPlainText()
    pd = ParametersDialog(win.session, ed.push_undo)
    keys = [pd.table.item(r, 0).text() for r in range(pd.table.rowCount())]
    assert "C.Kp" in keys and "gain" in keys
    r = keys.index("P.numerator") if "P.numerator" in keys else keys.index("C.Ki")
    pd.table.item(r, 1).setText("0.5")
    key = keys[r]
    comp_name, pname = key.rsplit(".", 1)
    assert ed.current_diagram().by_name(comp_name).params[pname] == "0.5"
    r = [pd.table.item(i, 0).text() for i in range(pd.table.rowCount())].index("gain")
    pd.table.item(r, 1).setText("8")
    assert win.session.project.globals[0]["value"] == "8"
    gd = GlobalsDialog(win.session.project.globals)
    gd.add_row("x", "1", "m", "")
    assert [g["name"] for g in gd.values()] == ["gain", "x"]
    QuickGuideDialog()
    for dlg in (d, pd, gd):
        dlg.close()


def test_open_examples_if_present(win):
    files = win.example_files()
    for p in files[:3]:
        assert win.open_file(str(p), ask=False)
        assert len(win.editor.scene.comp_items) == len(win.session.project.main.components)


def test_real_mouse_events(win, app):
    """Press/move/release on the view viewport: connect, move (one undo step), rubber band."""
    from PySide6.QtCore import QEvent, QPoint
    from PySide6.QtGui import QMouseEvent
    ed = win.editor
    view, vp = ed.view, ed.view.viewport()

    def send(kind, pt, mods=Qt.NoModifier):
        t = {"press": QEvent.MouseButtonPress, "move": QEvent.MouseMove,
             "release": QEvent.MouseButtonRelease}[kind]
        btn = Qt.NoButton if kind == "move" else Qt.LeftButton
        btns = Qt.NoButton if kind == "release" else Qt.LeftButton
        ev = QMouseEvent(t, QPointF(pt), QPointF(view.mapToGlobal(pt)), btn, btns, mods)
        QApplication.sendEvent(vp, ev)
        app.processEvents()

    def drag(a, b):
        a, b = view.mapFromScene(a), view.mapFromScene(b)
        send("press", a)
        for i in range(1, 6):
            send("move", QPoint(int(a.x() + (b.x() - a.x()) * i / 5), int(a.y() + (b.y() - a.y()) * i / 5)))
        send("release", b)

    c = ed.add_component("Constant", (0, 0), "c")
    g = ed.add_component("Gain", (150, 0), "g")
    view.resetTransform()
    view.centerOn(75, 0)
    app.processEvents()
    ci, gi = ed.scene.comp_items[c.id], ed.scene.comp_items[g.id]
    drag(ci.port_scene_pos("output"), gi.scenePos())
    dg = ed.current_diagram()
    assert [(x.src, x.dst) for x in dg.connections] == [((c.id, "output"), (g.id, "input"))]
    n = len(ed._undo)
    drag(gi.scenePos() + QPointF(0, 8), gi.scenePos() + QPointF(40, 48))
    assert dg.components[g.id].pos == (190.0, 40.0) and len(ed._undo) == n + 1
    ed.scene.clearSelection()
    drag(QPointF(-60, -80), QPointF(260, 120))
    assert set(ed.selected_ids()) >= {c.id, g.id}
