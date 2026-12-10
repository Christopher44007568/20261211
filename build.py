#!/usr/bin/env python3
"""Build the zero-dependency C++17 Huber core into build/libhuber.so."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "src" / "huber_core.cpp"
INCLUDE = ROOT / "include"
BUILD_DIR = ROOT / "build"
LIBRARY = BUILD_DIR / "libhuber.so"


def main() -> int:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    compiler = os.environ.get("CXX", "g++")
    command = [
        compiler,
        "-std=c++17",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Wshadow",
        "-Wpedantic",
        "-fPIC",
        "-shared",
        "-I",
        str(INCLUDE),
        str(SOURCE),
        "-o",
        str(LIBRARY),
    ]
    print(" ".join(command))
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        return completed.returncode
    print(LIBRARY)
    return 0


if __name__ == "__main__":
    sys.exit(main())
