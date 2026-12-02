"""Library panel: component tree with search; drag onto the canvas or double-click."""
from __future__ import annotations

from PySide6.QtCore import QMimeData, QSize, Qt, Signal
from PySide6.QtGui import QDrag, QIcon
from PySide6.QtWidgets import QAbstractItemView, QLineEdit, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from ..core import library as lib
from ..core import model as mdl
from . import icons
from .diagram import MIME_TYPE

TOP_ORDER = ["Bond Graph", "Iconic Diagrams", "Signal", "Interface"]
KEY_ROLE = Qt.UserRole + 1


class LibraryTree(QTreeWidget):
    def __init__(self):
        super().__init__()
        self.setHeaderHidden(True)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragOnly)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setIndentation(14)
        self.setUniformRowHeights(True)
        self.setAnimated(True)

    def mimeTypes(self):
        return [MIME_TYPE]

    def startDrag(self, actions):
        it = self.currentItem()
        key = it.data(0, KEY_ROLE) if it else None
        if not key:
            return
        md = QMimeData()
        md.setData(MIME_TYPE, key.encode())
        md.setText(key)
        drag = QDrag(self)
        drag.setMimeData(md)
        icon = it.icon(0)
        if not icon.isNull():
            drag.setPixmap(icon.pixmap(40, 40))
        drag.exec(Qt.CopyAction)


class LibraryPanel(QWidget):
    """Tree of component types grouped like 20-sim's library."""

    insertRequested = Signal(str)       # type key

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search components…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter)
        self.tree = LibraryTree()
        self.tree.setIconSize(QSize(26, 26))
        lay.addWidget(self.search)
        lay.addWidget(self.tree, 1)
        self.tree.itemDoubleClicked.connect(self._double)
        self.tree.itemActivated.connect(self._activated)
        self._populate()

    def _populate(self):
        self.tree.clear()
        groups: dict[str, dict[str, list]] = {}
        for cat, types in lib.categories().items():
            top, _, sub = cat.partition("/")
            groups.setdefault(top, {}).setdefault(sub, []).extend(types)
        order = TOP_ORDER + [g for g in groups if g not in TOP_ORDER]
        for top in order:
            if top not in groups:
                continue
            ti = QTreeWidgetItem([top])
            f = ti.font(0)
            f.setBold(True)
            ti.setFont(0, f)
            ti.setFlags(Qt.ItemIsEnabled)
            self.tree.addTopLevelItem(ti)
            for sub, types in groups[top].items():
                parent = ti
                if sub:
                    parent = QTreeWidgetItem([sub])
                    parent.setFlags(Qt.ItemIsEnabled)
                    ti.addChild(parent)
                    parent.setExpanded(top in ("Bond Graph", "Iconic Diagrams", "Signal"))
                for ct in types:
                    parent.addChild(self._type_item(ct.key, ct.name, ct.desc))
            if top in ("Bond Graph", "Iconic Diagrams", "Signal"):
                ti.setExpanded(True)
        si = self._type_item(mdl.SUBMODEL, "Submodel (empty)",
                             "An empty submodel: double-click it to open it, then add interface ports "
                             "(Interface group) and components inside. A submodel can have several "
                             "implementations.")
        f = si.font(0)
        f.setBold(True)
        si.setFont(0, f)
        self.tree.addTopLevelItem(si)

    def _type_item(self, key, name, desc):
        it = QTreeWidgetItem([name])
        it.setData(0, KEY_ROLE, key)
        it.setToolTip(0, f"<b>{name}</b> <i>({key})</i><br>{desc}<br><br>Drag onto the diagram or double-click.")
        it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsDragEnabled)
        try:
            it.setIcon(0, QIcon(icons.type_pixmap(key, 26)))
        except Exception:
            pass
        return it

    def _double(self, it, _col):
        key = it.data(0, KEY_ROLE)
        if key:
            self.insertRequested.emit(key)

    def _activated(self, it, _col):
        pass

    def filter(self, text: str):
        t = text.strip().lower()

        def visit(item) -> bool:
            key = item.data(0, KEY_ROLE)
            if key:
                hay = f"{item.text(0)} {key} {item.toolTip(0)}".lower()
                vis = not t or all(w in hay for w in t.split())
                item.setHidden(not vis)
                return vis
            any_vis = False
            for i in range(item.childCount()):
                any_vis |= visit(item.child(i))
            item.setHidden(not any_vis)
            if t and any_vis:
                item.setExpanded(True)
            return any_vis

        for i in range(self.tree.topLevelItemCount()):
            visit(self.tree.topLevelItem(i))

    def type_items(self) -> list:
        out = []

        def visit(item):
            if item.data(0, KEY_ROLE):
                out.append(item)
            for i in range(item.childCount()):
                visit(item.child(i))
        for i in range(self.tree.topLevelItemCount()):
            visit(self.tree.topLevelItem(i))
        return out
