#!/usr/bin/env python3
"""Run the unit suite and the independent acceptance gates."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    print("== unit tests ==")
    unit_result = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT,
        check=False,
    )
    if unit_result.returncode != 0:
        return unit_result.returncode

    print("== acceptance gates ==")
    import acceptance

    return acceptance.main()


if __name__ == "__main__":
    raise SystemExit(main())
