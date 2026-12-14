"""Updater: release parsing, download check and swapping the installed app."""
import hashlib
import os
import pathlib
import subprocess
import sys
import tarfile
import time

import pytest

from bondsim import __version__
from bondsim.core import update as up

DATA = {
    "tag_name": "v9.0.0", "html_url": "https://example.invalid/rel", "body": "## New\n- things",
    "assets": [
        {"name": "Bondsim-9.0.0-macOS-arm64.zip", "browser_download_url": "u-mac", "size": 10,
         "digest": "sha256:" + "a" * 64},
        {"name": "Bondsim-9.0.0-Windows-x64.zip", "browser_download_url": "u-win", "size": 11},
        {"name": "Bondsim-9.0.0-Linux-x86_64.tar.gz", "browser_download_url": "u-lin", "size": 12},
    ],
}


def test_versions():
    assert up.is_newer("1.10.0", "1.9.3") and up.is_newer("v2", "1.99.99")
    assert not up.is_newer("1.1.0", "1.1.0") and not up.is_newer("1.0.9", "1.1")


def test_parse_release_picks_this_systems_file():
    mac = up.parse_release(DATA, "macOS-arm64")
    assert mac.version == "9.0.0" and mac.newer and mac.asset_url == "u-mac" and mac.sha256 == "a" * 64
    assert up.parse_release(DATA, "Windows-x64").asset_url == "u-win"
    lin = up.parse_release(DATA, "Linux-x86_64")
    assert lin.asset_url == "u-lin" and lin.sha256 is None
    assert up.parse_release(DATA, "Linux-arm64").asset_url is None
    assert up.parse_release({**DATA, "tag_name": f"v{__version__}"}).newer is False


def test_download_verifies_checksum(tmp_path):
    src = tmp_path / "Bondsim-9.0.0-Linux-x86_64.tar.gz"
    src.write_bytes(b"payload" * 1000)
    good = hashlib.sha256(src.read_bytes()).hexdigest()
    out = tmp_path / "out"
    out.mkdir()
    rel = up.Release("9.0.0", "v9.0.0", "", asset_name=src.name, asset_url=src.as_uri(), sha256=good)
    seen = []
    path = up.download(rel, str(out), progress=seen.append)
    assert pathlib.Path(path).read_bytes() == src.read_bytes() and seen and seen[-1] == 1.0
    rel.sha256 = "0" * 64
    with pytest.raises(up.UpdateError, match="checksum"):
        up.download(rel, str(out))
    assert not (out / src.name).exists()


def test_install_target():
    assert up.install_target(frozen=False) is None
    if sys.platform == "darwin":
        assert up.install_target("/A/Bondsim.app/Contents/MacOS/Bondsim", frozen=True) == "/A/Bondsim.app"
    else:
        exe = os.path.join(os.path.abspath(os.sep), "opt", "Bondsim", "Bondsim")
        assert up.install_target(exe, frozen=True) == os.path.dirname(os.path.realpath(exe))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX helper script")
def test_install_swaps_app_after_the_app_quits(tmp_path):
    name = "Bondsim.app" if sys.platform == "darwin" else "Bondsim"
    target = tmp_path / "Apps" / name
    (target / "sub").mkdir(parents=True)
    (target / "version.txt").write_text("old")
    (target / "sub" / "old-only.txt").write_text("x")
    new = tmp_path / "build" / name
    (new / "sub").mkdir(parents=True)
    (new / "version.txt").write_text("new")
    exe = new / "sub" / "prog"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    os.symlink("version.txt", new / "link")
    if sys.platform == "darwin":
        archive = tmp_path / "Bondsim-9-macOS-arm64.zip"
        subprocess.run(["ditto", "-c", "-k", "--keepParent", str(new), str(archive)], check=True)
    else:
        archive = tmp_path / "Bondsim-9-Linux-x86_64.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(new, arcname=name)
    app = subprocess.Popen(["sleep", "1.5"])           # stands in for the running Bondsim
    helper = up.install(str(archive), str(target), pid=app.pid, relaunch=False)
    time.sleep(0.3)
    assert (target / "version.txt").read_text() == "old"      # nothing changes while the app runs
    app.wait()
    helper.wait(timeout=20)
    assert (target / "version.txt").read_text() == "new"
    assert not (target / "sub" / "old-only.txt").exists()
    assert os.access(target / "sub" / "prog", os.X_OK) and os.path.islink(target / "link")
    assert sorted(p.name for p in target.parent.iterdir()) == [name]    # no .old / .update left


def test_install_refuses_unwritable_location(tmp_path):
    if os.geteuid() == 0 if hasattr(os, "geteuid") else True:
        pytest.skip("permissions are not enforced")
    ro = tmp_path / "ro"
    (ro / "Bondsim").mkdir(parents=True)
    ro.chmod(0o555)
    try:
        with pytest.raises(up.UpdateError, match="permission"):
            up.install(str(tmp_path / "x.tar.gz"), str(ro / "Bondsim"))
    finally:
        ro.chmod(0o755)


def test_update_dialog(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    monkeypatch.setenv("BONDSIM_SETTINGS", str(tmp_path / "s.ini"))
    from bondsim.gui.mainwindow import MainWindow
    from bondsim.gui.updatewin import SKIP_KEY, UpdateDialog
    w = MainWindow()
    d = UpdateDialog(w, up.parse_release(DATA))
    assert "9.0.0 is available" in d.title.text()
    assert "git pull" in d.info.text() and not d.b_update.isVisibleTo(d)   # running from source
    assert d.b_page.isVisibleTo(d) and d.notes.isVisibleTo(d)
    d.skip()
    assert w.settings.value(SKIP_KEY) == "9.0.0"
    d2 = UpdateDialog(w, up.parse_release({**DATA, "tag_name": "v0.1"}))
    assert "up to date" in d2.title.text()
    d2.close()
    w.close()


def test_install_explains_app_translocation():
    with pytest.raises(up.UpdateError, match="Applications folder"):
        up.install("x.zip", "/private/var/folders/x/T/AppTranslocation/ABC/d/Bondsim.app")


def test_ssl_context_does_not_need_the_build_machines_certificates(monkeypatch):
    """A standalone build must not depend on the certificate folder of the computer it was
    built on (that made the update check fail on every other computer)."""
    import ssl
    monkeypatch.setenv("SSL_CERT_FILE", "/nonexistent")
    monkeypatch.setenv("SSL_CERT_DIR", "/nonexistent")
    ctx = up.ssl_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname
    monkeypatch.setattr(up.sys, "platform", "linux")
    ctx = up.ssl_context()                       # the certifi fallback
    assert ctx.cert_store_stats()["x509_ca"] > 100
