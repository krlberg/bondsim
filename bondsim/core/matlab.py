"""Optional bridge to a local MATLAB installation (used for 'Run in MATLAB')."""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import tempfile


def find_matlab() -> str | None:
    """Path of the matlab executable, or None."""
    exe = shutil.which("matlab")
    if exe:
        return exe
    apps = sorted(glob.glob("/Applications/MATLAB_R*.app/bin/matlab"), reverse=True)
    if apps:
        return apps[0]
    for pat in (r"C:\Program Files\MATLAB\R*\bin\matlab.exe", "/usr/local/MATLAB/R*/bin/matlab"):
        hits = sorted(glob.glob(pat), reverse=True)
        if hits:
            return hits[0]
    return None


def run_script(code: str, timeout: float = 300.0, cwd: str | None = None) -> tuple[int, str]:
    """Run MATLAB code in batch mode and return (exit code, output text).

    Starting MATLAB takes 10-30 s; run this from a worker thread.
    """
    exe = find_matlab()
    if exe is None:
        return 127, "MATLAB was not found."
    workdir = cwd or tempfile.mkdtemp(prefix="bondsim_matlab_")
    path = os.path.join(workdir, "bondsim_script.m")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(code)
    log = os.path.join(workdir, "matlab_output.txt")
    # write to a file, not pipes: MATLAB's helper daemon can inherit pipes and keep them open
    with open(log, "w") as fh:
        try:
            proc = subprocess.run([exe, "-batch", "bondsim_script"], cwd=workdir, stdout=fh,
                                  stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = 124
    with open(log, encoding="utf-8", errors="replace") as fh:
        out = fh.read()
    if code == 124:
        out += "\nMATLAB did not finish in time."
    return code, out


def open_in_matlab(path: str) -> bool:
    """Open a .m file in the MATLAB editor (macOS: via 'open')."""
    exe = find_matlab()
    if exe is None:
        return False
    app = exe.split("/bin/")[0] if exe.endswith("/bin/matlab") else None
    try:
        if app and app.endswith(".app"):
            subprocess.Popen(["open", "-a", app, path])
        else:
            subprocess.Popen([exe, "-r", f"edit('{path}')"])
        return True
    except OSError:
        return False
