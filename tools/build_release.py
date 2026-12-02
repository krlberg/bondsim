"""Build a standalone Bondsim.app and a zip for a GitHub release (macOS).

    .venv/bin/pip install pyinstaller
    .venv/bin/python tools/build_release.py

Output: release/Bondsim-<version>-macOS-<arch>.zip (contains Bondsim.app). Unlike
tools/make_app.py, this app carries its own Python and libraries, so it runs on a Mac
without this checkout or a virtual environment.
"""
from __future__ import annotations

import os
import platform
import plistlib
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


def main():
    build = os.path.join(REPO, "build", "pyinstaller")
    dist = os.path.join(REPO, "dist")
    out = os.path.join(REPO, "release")
    for d in (build, dist):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(build)
    os.makedirs(out, exist_ok=True)

    from make_app import make_icon
    icns = os.path.join(build, "Bondsim.icns")
    make_icon(icns)

    entry = os.path.join(build, "bondsim_main.py")
    with open(entry, "w") as fh:
        fh.write("import sys\nfrom bondsim.gui.app import main\nsys.exit(main(sys.argv))\n")

    sep = os.pathsep
    args = [
        sys.executable, "-m", "PyInstaller", entry,
        "--name", "Bondsim", "--windowed", "--noconfirm", "--clean",
        "--icon", icns,
        "--osx-bundle-identifier", "io.github.krlberg.bondsim",
        "--paths", REPO,
        "--workpath", build, "--distpath", dist, "--specpath", build,
        "--add-data", f"{os.path.join(REPO, 'examples', '*.bsim')}{sep}examples",
        "--add-data", f"{os.path.join(REPO, 'bondsim', 'gui', 'resources')}{sep}bondsim/gui/resources",
        "--collect-submodules", "bondsim",
        "--hidden-import", "matplotlib.backends.backend_qtagg",
    ]
    for m in EXCLUDE:
        args += ["--exclude-module", m]
    subprocess.run(args, check=True, cwd=REPO)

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

    arch = platform.machine()
    zip_path = os.path.join(out, f"Bondsim-{__version__}-macOS-{arch}.zip")
    if os.path.exists(zip_path):
        os.remove(zip_path)
    subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", app, zip_path], check=True)
    print("built", app)
    print("release zip", zip_path, f"({os.path.getsize(zip_path) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
