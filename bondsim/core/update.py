"""Updates from the GitHub releases of Bondsim.

``check()`` asks GitHub for the latest release and picks the download for this system.
``download()`` fetches it and checks its SHA-256 against the digest GitHub publishes.
``install()`` unpacks it next to the installed app and starts a small helper script that
waits for Bondsim to quit, swaps the old app for the new one and starts the new one.

Only standalone builds (made with tools/build_release.py) can replace themselves; when
Bondsim runs from a source checkout, ``install_target()`` is None and the caller should
point to ``git pull`` instead.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import ssl
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass, field

from .. import __version__

REPO = "krlberg/bondsim"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{REPO}/releases/latest"


class UpdateError(Exception):
    pass


@dataclass
class Release:
    version: str
    tag: str
    page: str
    notes: str = ""
    asset_name: str | None = None
    asset_url: str | None = None
    asset_size: int = 0
    sha256: str | None = None
    assets: list = field(default_factory=list)

    @property
    def newer(self) -> bool:
        return is_newer(self.version, __version__)


def version_tuple(v: str) -> tuple:
    nums = re.findall(r"\d+", v.split("-")[0].split("+")[0])
    return tuple(int(n) for n in nums[:3]) + (0,) * (3 - min(3, len(nums)))


def is_newer(candidate: str, current: str) -> bool:
    return version_tuple(candidate) > version_tuple(current)


def platform_tag() -> str:
    """The part of the release file name for this system, e.g. 'macOS-arm64'."""
    m = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}.get(m, m)
    if sys.platform == "darwin":
        return f"macOS-{arch}"
    if sys.platform == "win32":
        return f"Windows-{arch}"
    return f"Linux-{arch}"


def pick_asset(assets: list[dict], tag: str | None = None) -> dict | None:
    tag = tag or platform_tag()
    for a in assets:
        name = a.get("name", "")
        if f"-{tag}." in name and name.endswith((".zip", ".tar.gz")):
            return a
    return None


def parse_release(data: dict, tag: str | None = None) -> Release:
    version = data.get("tag_name", "").lstrip("vV")
    rel = Release(version=version, tag=data.get("tag_name", ""), page=data.get("html_url") or RELEASES_PAGE,
                  notes=data.get("body") or "", assets=[a.get("name") for a in data.get("assets", [])])
    a = pick_asset(data.get("assets", []), tag)
    if a:
        rel.asset_name = a["name"]
        rel.asset_url = a.get("browser_download_url")
        rel.asset_size = int(a.get("size") or 0)
        dig = a.get("digest") or ""
        if dig.startswith("sha256:"):
            rel.sha256 = dig.split(":", 1)[1].lower()
    return rel


def ssl_context() -> ssl.SSLContext:
    """Certificates to check GitHub with.

    A standalone build carries its own OpenSSL, which looks for certificates in a folder of
    the computer it was built on; elsewhere that folder is missing and every HTTPS request
    fails ("certificate verify failed").  So use the system's own certificate store on
    macOS and Windows (also right behind networks that inspect HTTPS), and the certificate
    list that ships with Bondsim (certifi) besides the system folders everywhere else."""
    if sys.platform in ("darwin", "win32"):
        try:
            import truststore
            return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        except Exception:  # noqa: BLE001 - fall back to the certificate list below
            pass
    ctx = ssl.create_default_context()
    try:
        import certifi
        ctx.load_verify_locations(certifi.where())
    except Exception:  # noqa: BLE001
        pass
    return ctx


def _open(req, timeout):
    return urllib.request.urlopen(req, timeout=timeout, context=ssl_context())


def _reason(err) -> str:
    text = str(getattr(err, "reason", None) or err)
    if "CERTIFICATE_VERIFY_FAILED" in text:
        return f"the secure connection could not be checked ({text})"
    return text


def _request(url: str, accept: str = "application/vnd.github+json"):
    # no personal data: only the program name and version
    return urllib.request.Request(url, headers={"Accept": accept, "User-Agent": f"Bondsim/{__version__}"})


def check(timeout: float = 10.0) -> Release:
    """Latest release on GitHub (raises UpdateError when offline or GitHub refuses)."""
    try:
        with _open(_request(API), timeout) as r:
            data = json.load(r)
    except Exception as err:  # noqa: BLE001
        raise UpdateError(f"could not reach GitHub: {_reason(err)}") from None
    return parse_release(data)


def download(rel: Release, dest_dir: str, progress=None, cancelled=None) -> str:
    """Download the release file for this system into dest_dir; verifies the SHA-256."""
    if not rel.asset_url:
        raise UpdateError(f"release {rel.version} has no download for {platform_tag()}")
    path = os.path.join(dest_dir, rel.asset_name)
    h = hashlib.sha256()
    try:
        with _open(_request(rel.asset_url, "application/octet-stream"), 30) as r, \
                open(path, "wb") as fh:
            total = int(r.headers.get("Content-Length") or rel.asset_size or 0)
            got = 0
            while True:
                if cancelled and cancelled():
                    raise UpdateError("cancelled")
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                h.update(chunk)
                got += len(chunk)
                if progress and total:
                    progress(min(1.0, got / total))
    except UpdateError:
        raise
    except Exception as err:  # noqa: BLE001
        raise UpdateError(f"download failed: {_reason(err)}") from None
    if rel.sha256 and h.hexdigest() != rel.sha256:
        os.remove(path)
        raise UpdateError("the download is damaged (checksum does not match); nothing was changed")
    return path


# ------------------------------------------------------------------ installing

def install_target(executable: str | None = None, frozen: bool | None = None) -> str | None:
    """The installed app to replace: Bondsim.app on macOS, the Bondsim folder elsewhere.
    None when not running from a standalone build."""
    frozen = getattr(sys, "frozen", False) if frozen is None else frozen
    if not frozen:
        return None
    exe = os.path.realpath(executable or sys.executable)
    if sys.platform == "darwin":
        app = os.path.dirname(os.path.dirname(os.path.dirname(exe)))     # …/Bondsim.app/Contents/MacOS/x
        return app if app.endswith(".app") else None
    return os.path.dirname(exe)


def _unpack(archive: str, staging: str) -> str:
    """Unpack into staging and return the path of the new app (Bondsim.app or Bondsim folder)."""
    os.makedirs(staging)
    if archive.endswith(".tar.gz"):
        with tarfile.open(archive) as tf:
            try:
                tf.extractall(staging, filter="data")
            except TypeError:       # Python without extraction filters
                tf.extractall(staging)
    elif sys.platform == "darwin":
        # ditto keeps the symlinks, permissions and signature of the app bundle
        subprocess.run(["ditto", "-x", "-k", archive, staging], check=True)
    else:
        with zipfile.ZipFile(archive) as zf:
            for n in zf.namelist():
                if n.startswith("/") or ".." in n.replace("\\", "/").split("/"):
                    raise UpdateError(f"unexpected path in the download: {n}")
            zf.extractall(staging)
    for name in ("Bondsim.app", "Bondsim"):
        p = os.path.join(staging, name)
        if os.path.isdir(p):
            return p
    raise UpdateError("the download does not contain Bondsim")


def _q(p: str) -> str:
    return "'" + p.replace("'", "'\\''") + "'"


def helper_script(target: str, new: str, pid: int, relaunch: bool) -> tuple[str, list[str]]:
    """Write the script that swaps the app once Bondsim (pid) has quit. Returns (path, command)."""
    old = target + ".old"
    staging = os.path.dirname(new)
    if sys.platform == "win32":
        exe = os.path.join(target, "Bondsim.exe")
        lines = ["@echo off", ":wait",
                 f'tasklist /FI "PID eq {pid}" 2>NUL | find "{pid}" >NUL',
                 "if not errorlevel 1 (timeout /t 1 /nobreak >NUL & goto wait)",
                 f'if exist "{old}" rmdir /s /q "{old}"',
                 f'move "{target}" "{old}" >NUL || goto fail',
                 f'move "{new}" "{target}" >NUL || (move "{old}" "{target}" >NUL & goto fail)',
                 f'rmdir /s /q "{old}"', f'rmdir /s /q "{staging}"']
        if relaunch:
            lines.append(f'start "" "{exe}"')
        lines += ["exit /b 0", ":fail", f'rmdir /s /q "{staging}"', "exit /b 1"]
        fd, path = tempfile.mkstemp(suffix=".cmd", prefix="bondsim-update-")
        with os.fdopen(fd, "w") as fh:
            fh.write("\r\n".join(lines) + "\r\n")
        return path, ["cmd", "/c", path]
    run = f"open {_q(target)}" if sys.platform == "darwin" else f"{_q(os.path.join(target, 'Bondsim'))} &"
    body = f"""#!/bin/sh
# Bondsim updater: wait for the running app to quit, then swap in the new version.
while kill -0 {pid} 2>/dev/null; do sleep 0.5; done
rm -rf {_q(old)}
mv {_q(target)} {_q(old)} || {{ rm -rf {_q(staging)}; exit 1; }}
if mv {_q(new)} {_q(target)}; then
    rm -rf {_q(old)}
else
    mv {_q(old)} {_q(target)}
fi
rm -rf {_q(staging)}
{run if relaunch else ':'}
rm -f "$0"
"""
    fd, path = tempfile.mkstemp(suffix=".sh", prefix="bondsim-update-")
    with os.fdopen(fd, "w") as fh:
        fh.write(body)
    os.chmod(path, 0o755)
    return path, ["/bin/sh", path]


def install(archive: str, target: str, pid: int | None = None, relaunch: bool = True) -> subprocess.Popen:
    """Unpack ``archive`` next to ``target`` and start the helper that replaces ``target``
    after process ``pid`` (default: this one) exits. The caller should quit right after."""
    parent = os.path.dirname(target)
    if "/AppTranslocation/" in target:
        raise UpdateError("macOS is running Bondsim from a temporary copy, which cannot be updated. "
                          "Quit Bondsim, move Bondsim.app into your Applications folder, open it from "
                          "there and update again.")
    if not os.access(parent, os.W_OK):
        raise UpdateError(f"no permission to write to {parent}; download the new version from "
                          f"{RELEASES_PAGE} and replace the app yourself")
    staging = target + ".update"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        new = _unpack(archive, staging)
    except Exception as err:
        shutil.rmtree(staging, ignore_errors=True)
        raise UpdateError(f"could not unpack the download: {err}") from None
    _path, cmd = helper_script(target, new, pid or os.getpid(), relaunch)
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, close_fds=True, **kw)
