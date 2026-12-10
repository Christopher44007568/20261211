#!/usr/bin/env python3
"""Command-line wrapper for the QAT throughput/memory gate."""

from __future__ import annotations

import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for candidate in [
    Path("/home/hj/.local/lib/python3.12/site-packages"),
    Path.home() / ".local" / "lib" / "python3.12" / "site-packages",
] + [Path(path) for path in glob.glob("/home/*/.local/lib/python3.*/site-packages")]:
    if candidate.is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from qat_perchannel.benchmark import main


if __name__ == "__main__":
    raise SystemExit(main())
