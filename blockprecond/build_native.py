"""Build the optional native block kernel."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "blockprecond" / "native" / "block_kernel.cpp"
OUTPUT = ROOT / "blockprecond" / "native" / "libblockprecond.so"


def build_library() -> Path:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "g++",
        "-O3",
        "-march=native",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-fPIC",
        "-shared",
        str(SOURCE),
        "-o",
        str(OUTPUT),
    ]
    completed = subprocess.run(command, check=False, text=True, capture_output=True)
    if completed.returncode != 0:
        sys.stderr.write(completed.stdout)
        sys.stderr.write(completed.stderr)
        raise SystemExit(completed.returncode)
    return OUTPUT


if __name__ == "__main__":
    path = build_library()
    print(f"built {path}")
