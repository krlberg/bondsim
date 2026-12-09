# Bondsim

Modelling and simulation of dynamic systems on macOS, with bond graphs, iconic
diagrams and block diagrams. Bondsim is written in Python (PySide6, SymPy, SciPy,
python-control) and can open 20-sim models.

## Download (macOS, Apple silicon)

1. Download `Bondsim-<version>-macOS-arm64.zip` from the
   [Releases page](https://github.com/krlberg/bondsim/releases/latest) and unzip it.
2. Move **Bondsim.app** to your Applications folder.
3. The first time, right-click the app and choose **Open**, then **Open** again. The app is not
   notarized by Apple, so a normal double-click is blocked the first time. If macOS says the app
   "is damaged", run `xattr -dr com.apple.quarantine /Applications/Bondsim.app` once.

To check an installation: `/Applications/Bondsim.app/Contents/MacOS/Bondsim --selftest`.

## Features

### Modelling
- **Iconic diagrams:**
  - Electrical: voltage and current sources, resistor, inductor, capacitor, ground, voltage and current sensors.
  - Mechanical (rotation and translation): DC motor, inertia, mass, dampers, springs, torque, force and velocity sources, fixed points, gearbox, wheel.
- **Bond graphs:** Se, Sf, MSe, MSf, R, C, I, TF, GY, MTF, MGY, 0- and 1-junctions, and De/Df/Dq sensors.
  - Causality is assigned automatically, including derivative causality: dependent storages are detected and handled.
  - Causal strokes are drawn on every bond and update as you edit.
- **Block diagrams:**
  - Sources: constant, step, ramp, sine, pulse, wave generator, noise, data from file.
  - Math and nonlinear: gain, sum, product, divide, expression, limiter, dead zone, abs, switch.
  - Continuous dynamics: integrator, differentiator, low-pass filter, transfer function, state space, matrix gain, PID.
  - Discrete: sample, hold, unit delay, discrete transfer function and discrete state space.
- **Equation blocks:** write a component's behaviour as equations, including `ddt(x) = …`.
- **Model structure:**
  - Submodels with several implementations, and switching between them.
  - Implode and explode, copy and paste.
  - Global and local parameters.
  - Undo and redo for every edit.
- **Show Equations:** the model's differential equations and (for linear models) its state-space
  matrices, written in the parameter names and shown as rendered LaTeX. Copy LaTeX or a complete
  document for Overleaf, optionally with a symbol legend.

### Simulation
- **Solvers:** Euler, RK4, RK23, RK45, DOP853, BDF, Radau and LSODA.
- **Hybrid models:** continuous models with discrete blocks, each sampled at its own rate.
- **Plots:**
  - Plot any variable against time or against another variable.
  - Keep and compare several runs.
  - Export the results to CSV or the figures to an image file.
- **Parameter sweeps.**
- **Measured data:** load CSV files, plot them next to the simulation, and fit model parameters to them with least squares.
- **2D animation:** cart-pendulum and wheel views.

### Linear analysis and control design
- **Linearization** around the initial state or any point of a simulation run.
  - Gives the transfer function and state-space form, with optional minimal realisation.
  - **Symbolic transfer functions** in the parameter names, e.g. k / (L J s² + (R J + L b) s + R b + k²),
    with LaTeX to copy into Overleaf (linear continuous models).
- **Plots:** Bode with exact gain and phase margins, Nyquist, pole-zero and step response.
- **Root locus:** with a gain probe.
- **Discretization (s→z):** Forward/backward Euler, Tustin, ZOH, FOH and matched.
- **Controller and observer design:**
  - Controllability and observability.
  - Pole placement, LQR, discrete LQR and Bryson's rule.
  - Observer design.
- **MATLAB:** export a `.m` script, or run it in a local MATLAB installation.

### Code generation and interoperability
- **C/C++ export:**
  - Plain C99 code with a C++ wrapper, a Makefile and a test harness.
  - RK4 integration with discrete blocks.
  - Compiles warning-free with gcc and clang, so it can also run on a Raspberry Pi.
- **20-sim import:**
  - Opens `.emx` and `.emz` models: submodels, implementations, interface ports, splitters, and SIDOPS equations (translated to Bondsim equations).
  - Anything that cannot be imported is listed in an import report.

### Limitations
- Saving in 20-sim format (`.emx`/`.emz`) is not supported. Bondsim's own format is `.bsim` (JSON).
- No multibonds (vector bonds).
- Some SIDOPS features in imported models are not supported and stop with a clear error:
  - `code` sections and vectors;
  - `sample`, `hold`, `dly`, `tdelay`, `random`.
- Animation is 2D only.

## Run from source

```bash
git clone https://github.com/krlberg/bondsim.git && cd bondsim
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest
.venv/bin/python -m bondsim            # start the editor
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q   # run the tests
```

`tools/make_app.py` builds a small launcher app that runs your checkout, and
`tools/build_release.py` builds the standalone app and release zip (needs `pip install pyinstaller`).

## Project layout

* `bondsim/core`: the engine (no GUI). It holds the model data, component library, equation
  compiler, simulator, linear analysis, fitting, C export and 20-sim import.
* `bondsim/gui`: the PySide6 application.
* `examples/`: small demo models. `make_examples.py` regenerates them.
* `tests/`: the test suite. Set `BONDSIM_EMX_DIR` to a folder of 20-sim models to also
  run the import tests on them.
