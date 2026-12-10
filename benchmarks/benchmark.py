#!/usr/bin/env python3
"""Convenience benchmark entry point for ``python benchmarks/benchmark.py``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gradient_penalty.benchmark import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
