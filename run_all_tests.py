#!/usr/bin/env python3
"""Run unit regressions and, unless requested otherwise, the full acceptance suite."""

from __future__ import annotations

import glob
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for candidate in glob.glob("/home/hj/.local/lib/python*/site-packages"):
    if Path(candidate).is_dir() and candidate not in sys.path:
        sys.path.insert(0, candidate)
site = Path.home() / ".local" / "lib" / "python3.12" / "site-packages"
if site.is_dir() and str(site) not in sys.path:
    sys.path.insert(0, str(site))


def main() -> int:
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), pattern="test_*.py", top_level_dir=str(ROOT))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1

    if "--tests-only" in sys.argv:
        print("\nALL UNIT TESTS PASSED")
        return 0

    from advbind.acceptance import main as run_acceptance_main

    return run_acceptance_main()


if __name__ == "__main__":
    raise SystemExit(main())
