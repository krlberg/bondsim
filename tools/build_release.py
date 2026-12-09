"""Build a standalone Bondsim for a GitHub release, on the platform it runs on.

    pip install pyinstaller
    python tools/build_release.py

Output in release/:
  macOS    Bondsim-<version>-macOS-<arch>.zip        (Bondsim.app)
  Windows  Bondsim-<version>-Windows-<arch>.zip      (Bondsim folder with Bondsim.exe)
  Linux    Bondsim-<version>-Linux-<arch>.tar.gz     (Bondsim folder with the Bondsim program,
                                                      icon and a .desktop file)
Each carries its own Python and libraries. PyInstaller cannot cross-compile, so build each
platform on that platform (the GitHub Actions workflow in .github/workflows does all three).
"""
from __future__ import annotations

import os
import platform
import plistlib
import tarfile
import zipfile
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))

from bondsim import __version__  # noqa: E402

EXCLUDE = [
    "tkinter", "IPython", "pytest", "PyInstaller",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel", "PySide6.QtWebSockets", "PySide6.QtPdf", "PySide6.QtPdfWidgets",
    "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets", "PySide6.QtQuick3D",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.Qt3DExtras", "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets", "PySide6.QtBluetooth", "PySide6.QtCharts", "PySide6.QtGraphs",
    "PySide6.QtDataVisualization", "PySide6.QtLocation", "PySide6.QtPositioning", "PySide6.QtSql",
    "PySide6.QtTest", "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtSensors",
    "PySide6.QtSerialPort", "PySide6.QtRemoteObjects", "PySide6.QtScxml", "PySide6.QtSpatialAudio",
    "PySide6.QtTextToSpeech", "PySide6.QtNfc", "PySide6.QtHttpServer",
]


ARCH = {"amd64": "x64", "x86_64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}

DESKTOP = """[Desktop Entry]
Type=Application
Name=Bondsim
Comment=Bond graph, block diagram and iconic modelling and simulation
Exec=Bondsim %f
Icon=bondsim
Terminal=false
Categories=Science;Engineering;Education;
MimeType=application/x-bondsim;
"""


def main():
    build = os.path.join(REPO, "build", "pyinstaller")
    dist = os.path.join(REPO, "dist")
    out = os.path.join(REPO, "release")
    for d in (build, dist):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(build)
    os.makedirs(out, exist_ok=True)

    from make_app import icon_image, make_icon
    if sys.platform == "darwin":
        icon = os.path.join(build, "Bondsim.icns")
        make_icon(icon)
    else:
        from PySide6.QtCore import Qt
        img = icon_image()
        icon = os.path.join(build, "Bondsim.ico" if sys.platform == "win32" else "Bondsim.png")
        size = 256
        ok = img.scaled(size, size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation).save(icon)
        if not ok:
            raise SystemExit(f"could not write {icon}")

    entry = os.path.join(build, "bondsim_main.py")
    with open(entry, "w") as fh:
        fh.write("import sys\nfrom bondsim.gui.app import main\nsys.exit(main(sys.argv))\n")

    sep = os.pathsep
    args = [
        sys.executable, "-m", "PyInstaller", entry,
        "--name", "Bondsim", "--windowed", "--noconfirm", "--clean",
        "--paths", REPO,
        "--workpath", build, "--distpath", dist, "--specpath", build,
        "--add-data", f"{os.path.join(REPO, 'examples', '*.bsim')}{sep}examples",
        "--add-data", f"{os.path.join(REPO, 'bondsim', 'gui', 'resources')}{sep}bondsim/gui/resources",
        "--collect-submodules", "bondsim",
        "--hidden-import", "matplotlib.backends.backend_qtagg",
    ]
    if sys.platform != "linux":
        args += ["--icon", icon]
    if sys.platform == "darwin":
        args += ["--osx-bundle-identifier", "io.github.krlberg.bondsim"]
    for m in EXCLUDE:
        args += ["--exclude-module", m]
    subprocess.run(args, check=True, cwd=REPO)

    arch = ARCH.get(platform.machine().lower(), platform.machine().lower())
    if sys.platform == "darwin":
        path = _package_mac(dist, out, arch)
    elif sys.platform == "win32":
        path = _package_windows(dist, out, arch)
    else:
        path = _package_linux(dist, out, arch, icon)
    print("release file", path, f"({os.path.getsize(path) / 1e6:.0f} MB)")


def _package_mac(dist, out, arch):
    app = os.path.join(dist, "Bondsim.app")
    info_path = os.path.join(app, "Contents", "Info.plist")
    with open(info_path, "rb") as fh:
        info = plistlib.load(fh)
    info.update({
        "CFBundleName": "Bondsim",
        "CFBundleDisplayName": "Bondsim",
        "CFBundleShortVersionString": __version__,
        "CFBundleVersion": __version__,
        "LSMinimumSystemVersion": "11.0",
        "NSHighResolutionCapable": True,
        "CFBundleDocumentTypes": [
            {"CFBundleTypeName": "Bondsim model", "CFBundleTypeExtensions": ["bsim"],
             "CFBundleTypeRole": "Editor", "LSHandlerRank": "Owner", "CFBundleTypeIconFile": "Bondsim"},
            {"CFBundleTypeName": "20-sim model", "CFBundleTypeExtensions": ["emx", "emz"],
             "CFBundleTypeRole": "Viewer", "LSHandlerRank": "Alternate"},
        ],
    })
    with open(info_path, "wb") as fh:
        plistlib.dump(info, fh)
    # ad-hoc signature (no Apple developer certificate): required on Apple silicon
    subprocess.run(["codesign", "--force", "--deep", "--sign", "-", app], check=True)
    zip_path = os.path.join(out, f"Bondsim-{__version__}-macOS-{arch}.zip")
    if os.path.exists(zip_path):
        os.remove(zip_path)
    subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", app, zip_path], check=True)
    return zip_path


def _package_windows(dist, out, arch):
    folder = os.path.join(dist, "Bondsim")
    zip_path = os.path.join(out, f"Bondsim-{__version__}-Windows-{arch}.zip")
    if os.path.exists(zip_path):
        os.remove(zip_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, _dirs, files in os.walk(folder):
            for f in files:
                full = os.path.join(root, f)
                zf.write(full, os.path.relpath(full, dist))
    return zip_path


def _package_linux(dist, out, arch, icon_png):
    folder = os.path.join(dist, "Bondsim")
    shutil.copy(icon_png, os.path.join(folder, "bondsim.png"))
    with open(os.path.join(folder, "bondsim.desktop"), "w") as fh:
        fh.write(DESKTOP)
    with open(os.path.join(folder, "install-desktop-entry.sh"), "w") as fh:
        fh.write("""#!/bin/sh
# Adds Bondsim to the application menu of the current user.
set -e
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HOME/.local/share/applications" "$HOME/.local/share/icons/hicolor/256x256/apps"
cp "$here/bondsim.png" "$HOME/.local/share/icons/hicolor/256x256/apps/bondsim.png"
sed "s|^Exec=Bondsim|Exec=\\"$here/Bondsim\\"|" "$here/bondsim.desktop" > "$HOME/.local/share/applications/bondsim.desktop"
echo "Bondsim added to the application menu."
""")
    os.chmod(os.path.join(folder, "install-desktop-entry.sh"), 0o755)
    tar_path = os.path.join(out, f"Bondsim-{__version__}-Linux-{arch}.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(folder, arcname="Bondsim")
    return tar_path


if __name__ == "__main__":
    main()
