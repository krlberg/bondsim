"""Help › Check for Updates…, and the optional check when Bondsim starts."""
from __future__ import annotations

import os
import shutil
import tempfile
import time

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton,
                               QTextBrowser, QVBoxLayout)

from .. import __version__
from ..core import update as up
from .workers import run_in_thread

AUTO_KEY = "updates/check_at_start"
LAST_KEY = "updates/last_check"
SKIP_KEY = "updates/skip_version"
DAY = 24 * 3600


class UpdateDialog(QDialog):
    def __init__(self, main, release: up.Release | None = None, parent=None):
        super().__init__(parent or main)
        self.main = main
        self.settings = main.settings
        self.release = release
        self._worker = None
        self._tmp = None
        self.setWindowTitle("Software Update")
        self.resize(560, 420)
        self.title = QLabel()
        self.title.setStyleSheet("font-size:15px; font-weight:bold;")
        self.title.setWordWrap(True)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.info.setOpenExternalLinks(True)
        self.notes = QTextBrowser()
        self.notes.setOpenExternalLinks(True)
        self.notes.hide()
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.hide()
        self.auto = QCheckBox("Check for updates when Bondsim starts")
        self.auto.setChecked(auto_check_enabled(self.settings))
        self.auto.toggled.connect(lambda on: self.settings.setValue(AUTO_KEY, bool(on)))
        self.b_update = QPushButton("Update and Restart")
        self.b_update.setDefault(True)
        self.b_update.clicked.connect(self.start_update)
        self.b_page = QPushButton("Open Download Page")
        self.b_page.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self.release.page if self.release
                                                                          else up.RELEASES_PAGE)))
        self.b_skip = QPushButton("Skip This Version")
        self.b_skip.clicked.connect(self.skip)
        self.b_close = QPushButton("Later")
        self.b_close.clicked.connect(self.reject)
        for b in (self.b_update, self.b_page, self.b_skip):
            b.hide()
        lay = QVBoxLayout(self)
        lay.addWidget(self.title)
        lay.addWidget(self.info)
        lay.addWidget(self.notes, 1)
        lay.addWidget(self.bar)
        lay.addStretch(0)
        lay.addWidget(self.auto)
        row = QHBoxLayout()
        row.addWidget(self.b_skip)
        row.addStretch(1)
        for b in (self.b_page, self.b_close, self.b_update):
            row.addWidget(b)
        lay.addLayout(row)
        if release is None:
            self.check()
        else:
            self.show_release(release)

    # ------------------------------------------------------------ checking
    def check(self):
        self.title.setText("Checking for updates…")
        self.info.setText("")
        self.b_close.setText("Close")
        self._worker = run_in_thread(self, lambda progress, cancelled: up.check(), on_done=self._checked,
                                     on_error=self._failed)

    def _checked(self, rel):
        self._worker = None
        self.settings.setValue(LAST_KEY, time.time())
        self.release = rel
        self.show_release(rel)

    def _failed(self, msg):
        self._worker = None
        self.bar.hide()
        self.title.setText("Could not check for updates")
        self.info.setText(f"{msg}<br><br>The releases are at <a href='{up.RELEASES_PAGE}'>{up.RELEASES_PAGE}</a>.")
        self.b_page.show()
        self.b_update.setEnabled(True)
        self.b_close.setEnabled(True)

    def show_release(self, rel: up.Release):
        if not rel.newer:
            self.title.setText("Bondsim is up to date")
            self.info.setText(f"You have version {__version__}; the latest release is {rel.version}.")
            self.b_close.setText("Close")
            return
        self.title.setText(f"Bondsim {rel.version} is available")
        target = up.install_target()
        if target is None:
            how = ("You are running Bondsim from source. Update it with <code>git pull</code> "
                   "(and <code>pip install -r requirements.txt</code>).")
        elif not rel.asset_url:
            how = f"There is no download for this system ({up.platform_tag()}) in this release."
        else:
            how = (f"Update and Restart downloads {rel.asset_name} ({rel.asset_size / 1e6:.0f} MB), "
                   f"replaces <code>{target}</code> and starts the new version.")
        self.info.setText(f"You have version {__version__}. {how}")
        if rel.notes:
            self.notes.setMarkdown(rel.notes)
            self.notes.show()
        self.b_update.setVisible(target is not None and bool(rel.asset_url))
        self.b_page.show()
        self.b_skip.show()

    def skip(self):
        if self.release:
            self.settings.setValue(SKIP_KEY, self.release.version)
        self.reject()

    # ------------------------------------------------------------ updating
    def start_update(self):
        target = up.install_target()
        if target is None or self.release is None:
            return
        self._tmp = tempfile.mkdtemp(prefix="bondsim-download-")
        self.bar.setValue(0)
        self.bar.show()
        self.b_update.setEnabled(False)
        self.b_skip.hide()
        self.info.setText(f"Downloading {self.release.asset_name}…")
        rel = self.release
        self._worker = run_in_thread(
            self, lambda progress, cancelled: up.download(rel, self._tmp, progress, cancelled),
            on_done=self._downloaded, on_error=self._failed,
            on_progress=lambda f: self.bar.setValue(int(f * 1000)))

    def _downloaded(self, archive):
        self._worker = None
        # unsaved work is handled before anything is replaced
        if not self.main.maybe_save():
            self.info.setText("Update cancelled; nothing was changed.")
            self.b_update.setEnabled(True)
            return
        try:
            up.install(archive, up.install_target())
        except up.UpdateError as err:
            self._failed(str(err))
            return
        self.main.force_close = True
        self.info.setText("Restarting…")
        QApplication.processEvents()
        QApplication.closeAllWindows()
        QApplication.quit()

    def reject(self):
        if self._worker is not None:
            self._worker.cancel()
        super().reject()

    def done(self, r):
        if self._tmp:
            shutil.rmtree(self._tmp, ignore_errors=True)
        super().done(r)


def auto_check_enabled(settings) -> bool:
    v = settings.value(AUTO_KEY, True)
    return v not in (False, "false", "0", 0)


def check_at_start(main):
    """Look for a new release once a day (in the background); show the dialog only if there
    is one the user did not skip."""
    if os.environ.get("BONDSIM_NO_UPDATE_CHECK") or not auto_check_enabled(main.settings):
        return
    try:
        last = float(main.settings.value(LAST_KEY, 0) or 0)
    except (TypeError, ValueError):
        last = 0
    if time.time() - last < DAY:
        return

    def done(rel):
        main.settings.setValue(LAST_KEY, time.time())
        if rel.newer and str(main.settings.value(SKIP_KEY, "")) != rel.version:
            UpdateDialog(main, rel).show()

    main._update_worker = run_in_thread(main, lambda progress, cancelled: up.check(), on_done=done,
                                        on_error=lambda msg: None)
