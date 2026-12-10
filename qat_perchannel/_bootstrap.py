"""Import-path bootstrap for development and evaluation containers.

The platform sometimes runs Codex with an isolated ``HOME`` while PyTorch was
installed into the ordinary user site-packages.  The project entry points add
the same paths explicitly before importing Torch.  This module is imported by
the package initializer and therefore also covers ``python -m qat_perchannel``.
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path


def ensure_torch_importable() -> None:
    try:
        import torch  # noqa: F401
        return
    except ImportError:
        pass

    candidates = [
        Path("/home/hj/.local/lib/python3.12/site-packages"),
        Path.home() / ".local" / "lib" / "python3.12" / "site-packages",
    ]
    candidates.extend(
        Path(path)
        for path in glob.glob("/home/*/.local/lib/python3.*/site-packages")
    )

    for candidate in candidates:
        if (candidate / "torch" / "__init__.py").is_file() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))


ensure_torch_importable()
