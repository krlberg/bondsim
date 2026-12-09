"""Platform wording for keyboard shortcuts in help texts and tooltips."""
from __future__ import annotations

import sys

MAC = sys.platform == "darwin"


def keys(text: str) -> str:
    """Help texts are written with macOS key names; use Ctrl on Windows and Linux."""
    return text if MAC else text.replace("Cmd+", "Ctrl+")
