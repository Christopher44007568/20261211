#!/usr/bin/env python3
"""Root acceptance entry point."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gradient_codec.acceptance import main


if __name__ == "__main__":
    raise SystemExit(main())
