#!/usr/bin/env python3
"""Minimal usage examples for the complex FFT batch kernel."""

from __future__ import annotations

import cmath
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from complex_fft_batch import batch_fft  # noqa: E402


def main() -> None:
    empty = batch_fft([])
    single = batch_fft([1 + 2j])
    impulse = batch_fft([1 + 0j, 0j, 0j, 0j])

    n = 8
    last_tone = [cmath.exp(-2j * math.pi * k / n) for k in range(n)]
    spectrum = batch_fft(last_tone)

    batches = [
        [1 + 0j, 0j, 0j, 0j],
        [cmath.exp(-2j * math.pi * k / 16) for k in range(16)],
    ]
    grouped = batch_fft(batches)

    print("empty:", empty, type(empty).__name__)
    print("single:", single, type(single[0]).__name__)
    print("impulse bins:", [round(value.real, 12) for value in impulse])
    print("last-bin tone N=8, k=N-1:", spectrum[-1])
    print("batch lengths:", [len(row) for row in grouped])
    print("second batch last bin:", grouped[1][-1])


if __name__ == "__main__":
    main()
