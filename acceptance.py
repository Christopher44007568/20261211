#!/usr/bin/env python3
"""Root entry point for the Python acceptance suite."""

import sys
from pathlib import Path
import runpy

if __name__ == "__main__":
    tests_directory = Path(__file__).resolve().parent / "tests"
    sys.path.insert(0, str(tests_directory))
    runpy.run_path(str(tests_directory / "acceptance.py"), run_name="__main__")
