"""Build the optional fused CPU QAT kernel with the system C++ compiler."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "native" / "qat_kernel.cpp"
OUTPUT_DIR = Path(__file__).resolve().parent / "_native"
OUTPUT = OUTPUT_DIR / "libqat_qat_kernel.so"


def build() -> Path:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"native source not found: {SOURCE}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    compiler = os.environ.get("QAT_CXX", "g++")
    command = [
        compiler,
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wno-unknown-pragmas",
        str(SOURCE),
        "-o",
        str(OUTPUT),
    ]
    print(" ".join(command))
    subprocess.check_call(command)
    print(f"built {OUTPUT}")
    return OUTPUT


def main() -> int:
    try:
        build()
    except subprocess.CalledProcessError as error:
        print(f"native build failed with exit code {error.returncode}", file=sys.stderr)
        return error.returncode or 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
