"""Runtime helpers for environments where the user-site NumPy is not on sys.path."""

from __future__ import annotations

import glob
import sys
from pathlib import Path


def ensure_numpy() -> None:
    """Import NumPy after adding known local site-packages locations.

    The evaluation workspace can be launched with HOME pointed at a relay
    directory while the numerical dependencies were installed under the real
    user home.  This helper keeps the package usable from a plain ``python3``
    invocation without requiring a virtual environment.
    """

    try:
        import numpy  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    candidates = [
        Path("/home/hj/.local/lib/python3.12/site-packages"),
        Path.home() / ".local/lib/python3.12/site-packages",
    ]
    candidates.extend(
        Path(path)
        for path in glob.glob("/home/hj/.local/lib/python3.*/site-packages")
    )

    for candidate in candidates:
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))

    import numpy  # noqa: F401


ensure_numpy()
