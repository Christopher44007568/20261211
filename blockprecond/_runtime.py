"""Runtime helpers for environments whose user site is outside HOME.

The feedback harness sometimes launches Codex with an isolated HOME while
NumPy is installed in the real user's site-packages.  The fallback paths are
only used when ``numpy`` cannot already be imported.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def ensure_numpy_path() -> None:
    try:
        import numpy  # noqa: F401

        return
    except ImportError:
        pass

    candidates = [
        Path("/home/hj/.local/lib/python3.12/site-packages"),
        Path.home() / ".local" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages",
        Path("/usr/local/lib/python3.12/dist-packages"),
    ]
    extra = os.environ.get("BLOCKPRECOND_PYTHONPATH", "")
    if extra:
        candidates.extend(Path(item) for item in extra.split(os.pathsep) if item)

    for path in candidates:
        if path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


ensure_numpy_path()
