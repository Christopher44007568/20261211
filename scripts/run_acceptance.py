#!/usr/bin/env python3
"""Run the complete acceptance matrix and write artifacts/acceptance-report.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tensor_relay.acceptance import main


if __name__ == "__main__":
    raise SystemExit(main())
