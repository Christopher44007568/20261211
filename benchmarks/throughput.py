#!/usr/bin/env python3
"""Command-line entry point for the throughput and memory gate."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mw_lp_matmul.benchmark import main

if __name__ == "__main__":
    raise SystemExit(main())
