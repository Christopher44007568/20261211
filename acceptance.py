#!/usr/bin/env python3
"""Root entry point for the complete advbind acceptance suite."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from advbind.acceptance import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
