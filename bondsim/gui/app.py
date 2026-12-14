"""Application entry point: ``python -m bondsim [model.bsim]``."""
from __future__ import annotations

import os
import sys


def main(argv=None) -> int:
    args = list(sys.argv if argv is None else argv)
    if "--selftest" in args[1:]:
        from ..selftest import run
        return run()
    if "--version" in args[1:]:
        from .. import __version__
        print(f"Bondsim {__version__}")
        return 0
    if "--check-update" in args[1:]:
        from .. import __version__
        from ..core import update
        try:
            rel = update.check()
        except update.UpdateError as err:
            print(f"Bondsim {__version__}: {err}")
            return 1
        print(f"Bondsim {__version__}; latest release {rel.version}"
              + (f" ({rel.asset_name})" if rel.asset_name else ""))
        return 0
    from PySide6.QtCore import QEvent, QObject, Qt, QTimer
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from .mainwindow import MainWindow
    from .session import Session

    argv = list(sys.argv if argv is None else argv)
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("Bondsim")
    app.setOrganizationName("Bondsim")
    app.setApplicationDisplayName("Bondsim")
    icon = os.path.join(os.path.dirname(__file__), "resources", "icon.png")
    if os.path.exists(icon):
        app.setWindowIcon(QIcon(icon))
    if hasattr(Qt, "AA_DontShowIconsInMenus"):
        app.setAttribute(Qt.AA_DontShowIconsInMenus, True)
    _light_theme(app)
    files = [a for a in argv[1:] if not a.startswith("-") and os.path.exists(a)]
    win = MainWindow(Session(), files[0] if files else None)

    class _FileOpen(QObject):
        """macOS sends a FileOpen event when a .bsim/.emx is double-clicked in Finder."""

        def eventFilter(self, obj, ev):
            if ev.type() == QEvent.FileOpen:
                path = ev.file()
                if path:
                    QTimer.singleShot(0, lambda p=path: win.open_file(p))
                return True
            return False

    opener = _FileOpen(app)
    app.installEventFilter(opener)
    win.show()
    win.raise_()
    from .updatewin import check_at_start
    QTimer.singleShot(4000, lambda: check_at_start(win))
    return app.exec()


def _light_theme(app):
    """Diagrams, icons and plots are drawn for a light background, so use a light
    theme even when the system is in dark mode."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QPalette
    try:
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    except AttributeError:
        pass
    app.setStyle("Fusion")
    pal = QPalette()
    c = {QPalette.Window: "#ececec", QPalette.WindowText: "#1d1d1f", QPalette.Base: "#ffffff",
         QPalette.AlternateBase: "#f5f5f7", QPalette.ToolTipBase: "#fffbe6", QPalette.ToolTipText: "#1d1d1f",
         QPalette.Text: "#1d1d1f", QPalette.Button: "#f4f4f4", QPalette.ButtonText: "#1d1d1f",
         QPalette.BrightText: "#d70015", QPalette.Highlight: "#2f6fd6", QPalette.HighlightedText: "#ffffff",
         QPalette.Link: "#2f6fd6", QPalette.PlaceholderText: "#8a8a8e", QPalette.Mid: "#c8c8c8",
         QPalette.Dark: "#a0a0a0", QPalette.Light: "#ffffff", QPalette.Midlight: "#e6e6e6",
         QPalette.Shadow: "#7a7a7a"}
    for role, col in c.items():
        pal.setColor(role, QColor(col))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor("#a6a6a6"))
    app.setPalette(pal)


if __name__ == "__main__":
    sys.exit(main())
