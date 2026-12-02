import os

import numpy as np
import pytest

from bondsim.core.compiler import compile_project
from bondsim.core.emx import import_emx
from bondsim.core.simulator import simulate

# Optional folder with 20-sim models to test the importer on (searched recursively).
BASE = os.environ.get("BONDSIM_EMX_DIR", "")


def external_models():
    if not BASE or not os.path.isdir(BASE):
        return []
    out = []
    for root, _dirs, files in os.walk(BASE):
        out += [os.path.join(root, f) for f in files if f.lower().endswith((".emx", ".emz"))]
    return sorted(out)


def find_model(name):
    """Path of an external model called ``name`` (or skip the test)."""
    for path in external_models():
        if os.path.basename(path) == name:
            return path
    pytest.skip(f"{name} not found (set BONDSIM_EMX_DIR)")


@pytest.mark.parametrize("path", external_models() or [None])
def test_external_models_import_and_run(path):
    if path is None:
        pytest.skip("no external 20-sim models (set BONDSIM_EMX_DIR)")
    p, rep = import_emx(path)
    cm = compile_project(p)
    r = simulate(cm, {"t_end": 2.0})
    assert len(r.t) > 10


def test_ideal_motor_values():
    path = find_model("FirstModel.emx")
    p, _ = import_emx(path)
    r = simulate(compile_project(p), {"t_end": 2.0})
    # ideal motor at 24 V, k = 0.6: omega = 40 rad/s, phi = 80 rad, distance = r*phi = 4 m
    assert abs(r["Inertia.phi"][-1] - 80) < 1e-6
    assert abs(r["Inertia.distance"][-1] - 4) < 1e-6


def test_implementation_switch_after_import():
    path = find_model("2ndModel.emx")
    from bondsim.core import model as m
    p, _ = import_emx(path)
    motor, _ = m.find_path(p, "Motor.DCmotor")
    assert set(motor.implementations) >= {"default", "IR"}
    motor.active = "IR"
    r = simulate(compile_project(p), {"t_end": 2.0})
    assert np.isfinite(r["omega[Motor.p2.outer]"][-1])
