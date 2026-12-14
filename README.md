# Bondsim

Modelling and simulation of dynamic systems on macOS, Windows and Linux, with bond graphs, iconic
diagrams and block diagrams. Bondsim is written in Python (PySide6, SymPy, SciPy,
python-control) and can open and save 20-sim models.

## Download

Get the file for your system from the
[Releases page](https://github.com/krlberg/bondsim/releases/latest). Each one carries its own
Python, so nothing else needs to be installed.

**macOS (Apple silicon)**: easiest is to install it from Terminal:

```bash
curl -fsSL https://raw.githubusercontent.com/krlberg/bondsim/main/tools/install-mac.sh | sh
```

This downloads the latest `Bondsim-<version>-macOS-arm64.zip`, checks its checksum, puts
**Bondsim.app** in Applications and opens it. Run it again any time to update.

The app is not notarized by Apple (that needs a paid developer account), so when you download
the zip in a browser instead, macOS blocks it the first time ("Apple could not verify…"):
1. Unzip it, move **Bondsim.app** to Applications and double-click it; click **Done**.
2. Open **System Settings › Privacy & Security**, scroll down to *"Bondsim" was blocked…* and
   click **Open Anyway**, then confirm. (Right-click › Open no longer works on macOS 15 and later.)

Or remove the block in Terminal: `xattr -dr com.apple.quarantine /Applications/Bondsim.app`.

**Windows (64-bit)**: `Bondsim-<version>-Windows-x64.zip`
1. Unzip it (right-click › Extract All) and keep the **Bondsim** folder together.
2. Start **Bondsim.exe**. The app is not signed, so Windows SmartScreen may warn the first time:
   choose **More info › Run anyway**.

**Linux (x86-64)**: `Bondsim-<version>-Linux-x86_64.tar.gz`
1. `tar xzf Bondsim-*-Linux-x86_64.tar.gz` and run `Bondsim/Bondsim`.
2. Optional: `Bondsim/install-desktop-entry.sh` adds it to your application menu.

**Updates**: Bondsim checks GitHub for a new release once a day (turn this off in
*Help › Check for Updates…*). *Update and Restart* downloads the file for your system, checks
its SHA-256 against the one GitHub publishes, replaces the installed app and restarts it.

To check an installation, start the program with `--selftest` (on macOS:
`/Applications/Bondsim.app/Contents/MacOS/Bondsim --selftest`).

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
- **20-sim export** (File › Export as 20-sim Model):
  - Saves the model as a 20-sim `.emx` file. Every part is written with its own SIDOPS equations, so the file does not need Bondsim's library.
  - Keeps submodels and their implementations, global parameters, and the run settings (start and finish time).
  - Adds splitters where one signal goes to several inputs, and nodes where three or more wires meet.
  - Discrete blocks, noise and data-from-file blocks have no exact equivalent yet: they are written as an approximation and listed in a warning, so you can swap in the 20-sim library block.

### Limitations
- Bondsim's own format is `.bsim` (JSON). 20-sim export writes `.emx` only (not `.emz`).
- No multibonds (vector bonds).
- Some SIDOPS features in imported models are not supported and stop with a clear error:
  - `code` sections and vectors;
  - `sample`, `hold`, `dly`, `tdelay`, `random`.
- Animation is 2D only.

## Run from source

```bash
git clone https://github.com/krlberg/bondsim.git && cd bondsim
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest
# (Windows: py -m venv .venv, then .venv\Scripts\python instead of .venv/bin/python)
.venv/bin/python -m bondsim            # start the editor
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q   # run the tests
```

`tools/make_app.py` builds a small launcher app that runs your checkout, and
`tools/build_release.py` builds the standalone app for the system it runs on (needs
`pip install pyinstaller`). The GitHub Actions workflow builds all three platforms and
attaches them to the release when a `v*` tag is pushed.

## Project layout

* `bondsim/core`: the engine (no GUI). It holds the model data, component library, equation
  compiler, simulator, linear analysis, fitting, C export and 20-sim import/export.
* `bondsim/gui`: the PySide6 application.
* `examples/`: small demo models. `make_examples.py` regenerates them.
* `tests/`: the test suite. Set `BONDSIM_EMX_DIR` to a folder of 20-sim models to also
  run the import tests on them.
