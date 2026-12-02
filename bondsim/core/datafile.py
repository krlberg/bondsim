"""Loading measured data (CSV / TXT / 20-sim 4C exports)."""
from __future__ import annotations

import csv
import io
import re

import numpy as np


def load_columns(path: str) -> np.ndarray:
    """Return a float array (rows x columns). Header lines are skipped."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    return parse_columns(text)


def load_table(path: str) -> tuple[list[str], np.ndarray]:
    """Like load_columns but also returns column names (from the last header line)."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    names, data = _parse(text)
    return names, data


def parse_columns(text: str) -> np.ndarray:
    return _parse(text)[1]


def _sniff_sep(line: str) -> str | None:
    for sep in ("\t", ";", ","):
        if sep in line:
            return sep
    return None


def _data_sep(lines: list[str]) -> str | None:
    """Separator, taken from the first line that starts like a number (not from a
    title or header line such as 'Run 3, motor')."""
    for s in lines:
        if re.match(r'^"?[-+.]?\d', s):
            sep = _sniff_sep(s)
            if sep == ",":
                toks = s.split()
                if len(toks) > 1:   # '0,5  1,5': decimal commas separated by blanks
                    try:
                        [float(t.replace(",", ".")) for t in toks]
                        return None
                    except ValueError:
                        pass
            return sep
    return _sniff_sep(lines[0]) if lines else None


def _parse(text: str):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    lines = [s for s in lines if not s.startswith(("#", "%", "//"))]
    rows: list[list[float]] = []
    header: list[str] = []
    sep = _data_sep(lines)
    for s in lines:
        parts = next(csv.reader(io.StringIO(s), delimiter=sep)) if sep else s.split()
        parts = [p.strip().strip('"') for p in parts if p.strip() != ""]
        try:
            vals = [float(p.replace(",", ".")) if sep != "," else float(p) for p in parts]
        except ValueError:
            if not rows:
                header = parts
            continue
        if rows and len(vals) != len(rows[0]):
            continue
        rows.append(vals)
    if not rows:
        raise ValueError("no numeric data found in file")
    data = np.array(rows, dtype=float)
    if len(header) != data.shape[1]:
        header = [f"column {i + 1}" for i in range(data.shape[1])]
    return header, data
