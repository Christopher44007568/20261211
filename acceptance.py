#!/usr/bin/env python3
"""Public acceptance entry point.

The full runner is implemented in ``run_all_tests.py`` so both
``python3 acceptance.py`` and ``bash scripts/run_checks.sh`` use the same
deterministic checks and artifact layout.
"""

from __future__ import annotations

from run_all_tests import main


if __name__ == "__main__":
    raise SystemExit(main())
