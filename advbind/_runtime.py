"""Runtime bootstrap for machines where dependencies live in the real user home."""

from __future__ import annotations

import glob
import sys
from pathlib import Path


def ensure_site_packages() -> None:
    """Add the known CPU PyTorch/NumPy site-packages location if needed."""
    try:
        import torch  # noqa: F401
        import numpy  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    candidates = [
        Path.home() / ".local" / "lib" / "python3.12" / "site-packages",
        Path("/home/hj/.local/lib/python3.12/site-packages"),
    ]
    candidates.extend(
        Path(path)
        for path in glob.glob("/home/*/.local/lib/python3.12/site-packages")
    )

    for candidate in candidates:
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))


def ensure_torch():
    ensure_site_packages()
    import torch

    return torch
