#!/usr/bin/env python3
"""Thin root entry point for the full distillation acceptance suite."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for candidate in (
    ROOT,
    Path.home() / ".local" / "lib" / "python3.12" / "site-packages",
    Path("/home/hj/.local/lib/python3.12/site-packages"),
    Path("/usr/local/lib/python3.12/dist-packages"),
):
    candidate_text = str(candidate)
    if candidate.exists() and candidate_text not in sys.path:
        sys.path.insert(0, candidate_text)

from distill_shard.verification import main


if __name__ == "__main__":
    raise SystemExit(main())
