#!/usr/bin/env python3
"""Build the zero-dependency C core used by the stringdict package."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "stringdict" / "native" / "stringdict.c"
OUTPUT = ROOT / "stringdict" / "libstringdict.so"


def choose_compiler() -> str:
    configured = os.environ.get("CC")
    if configured:
        return configured
    for name in ("cc", "gcc", "clang"):
        compiler = shutil.which(name)
        if compiler:
            return compiler
    raise RuntimeError("No C compiler found. Install gcc, clang, or set CC.")


def build() -> Path:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Native source is missing: {SOURCE}")

    compiler = choose_compiler()
    command = [
        compiler,
        "-std=c11",
        "-O3",
        "-DNDEBUG",
        "-Wall",
        "-Wextra",
        "-fPIC",
        "-shared",
        str(SOURCE),
        "-o",
        str(OUTPUT),
    ]
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise RuntimeError(f"Native build failed with exit code {result.returncode}")
    return OUTPUT


if __name__ == "__main__":
    path = build()
    print(f"built {path}")
