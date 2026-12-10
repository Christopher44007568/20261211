#!/usr/bin/env python3
"""Convenience wrapper for ``python -m blockprecond.benchmark``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = Path("/home/hj/.local/lib/python3.12/site-packages")
for path in (str(SITE), str(ROOT)):
    if Path(path).is_dir() and path not in sys.path:
        sys.path.insert(0, path)

from blockprecond.benchmark import main

if __name__ == "__main__":
    raise SystemExit(main())
