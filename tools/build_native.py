#!/usr/bin/env python3
"""Build the optional C++17 DCGN kernel shared library."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "cpp" / "dcgn_core.cpp"
BUILD_DIR = ROOT / "build"
LIBRARY = BUILD_DIR / "libdcgn.so"


def find_cxx() -> str:
    candidates = (
        os.environ.get("DCGN_CXX"),
        "g++",
        "clang++",
        "c++",
        "/home/hj/.local/bin/g++",
        "/home/hj/.local/gpp13/usr/bin/x86_64-linux-gnu-g++-13",
        "/usr/bin/g++",
        "/usr/bin/x86_64-linux-gnu-g++-13",
    )
    for candidate in candidates:
        if not candidate:
            continue
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    raise RuntimeError("no C++ compiler found; install g++ or clang++")


def build_library(*, verbose: bool = True) -> Path:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"missing native source: {SOURCE}")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    compiler = find_cxx()
    command = [
        compiler,
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        "-Wno-unknown-pragmas",
        str(SOURCE),
        "-o",
        str(LIBRARY),
    ]
    # The distributed executor provides node-level concurrency through Python
    # threads.  Keeping the native library free of an OpenMP runtime dependency
    # also makes it build in minimal toolchains where libgomp is static-only.
    if verbose:
        print("+", " ".join(command))
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    if verbose and completed.stdout:
        print(completed.stdout, end="")
    if completed.returncode != 0:
        if completed.stderr:
            print(completed.stderr, file=sys.stderr, end="")
        raise RuntimeError(f"native build failed with exit code {completed.returncode}")
    if verbose and completed.stderr:
        print(completed.stderr, file=sys.stderr, end="")
    return LIBRARY


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quiet", action="store_true", help="suppress compiler output")
    args = parser.parse_args()
    try:
        path = build_library(verbose=not args.quiet)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"built {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
