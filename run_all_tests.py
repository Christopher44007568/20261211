#!/usr/bin/env python3
"""Run all unittest regressions and the full acceptance artifact generation."""

from __future__ import annotations

import glob
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for candidate in glob.glob("/home/hj/.local/lib/python*/site-packages") + [
    str(Path.home() / ".local" / "lib" / "python3.12" / "site-packages"),
]:
    if Path(candidate).is_dir() and candidate not in sys.path:
        sys.path.insert(0, candidate)


def main() -> int:
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), pattern="test_*.py", top_level_dir=str(ROOT))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1

    if "--no-acceptance" in sys.argv:
        print("\nALL UNITTESTS PASSED (acceptance skipped)")
        return 0

    from acceptance import run_acceptance

    correctness, benchmark = run_acceptance()
    if not correctness["all_passed"]:
        print("CORRECTNESS ACCEPTANCE FAILED", file=sys.stderr)
        return 1
    if not benchmark["passed"]:
        print("PERFORMANCE/MEMORY ACCEPTANCE FAILED", file=sys.stderr)
        return 1

    print("\nALL TEST, CORRECTNESS, DETERMINISM, THROUGHPUT, AND MEMORY GATES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
