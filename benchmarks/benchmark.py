"""Speed and peak-memory checks for vectorized scoring.

Run directly:

    python benchmarks/benchmark.py
    python benchmarks/benchmark.py --memory

Speed must be at least 2x the per-region loop. Peak extra memory during
forward evaluation must stay below 0.3x of target + prediction bytes,
so total peak resident data stays below 1.3x of the input size.
"""

import gc
import os
import subprocess
import sys
import time

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

import torch

from region_overlap import per_region_reference, region_overlap_score

SPEED_C, SPEED_M = 12, 3_000_000
MEM_C, MEM_M = 8, 8_000_000
ITERS = 5


def _time(function, iters=ITERS):
    function()
    best = float("inf")
    for _ in range(iters):
        start = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - start)
    return best


def check_speed():
    generator = torch.Generator().manual_seed(0)
    pred = torch.rand(SPEED_C, SPEED_M, generator=generator)
    target = torch.randint(
        0, SPEED_C, (SPEED_M,), generator=generator
    )

    vectorized = _time(
        lambda: region_overlap_score(
            pred, target, num_regions=SPEED_C
        )
    )
    reference = _time(
        lambda: per_region_reference(
            pred, target, num_regions=SPEED_C
        )
    )
    speedup = reference / vectorized
    print(
        f"vectorized: {vectorized * 1e3:8.2f} ms   "
        f"per-region loop: {reference * 1e3:8.2f} ms   "
        f"speedup: {speedup:.2f}x"
    )
    assert speedup >= 2.0, (
        f"speedup {speedup:.2f}x below required 2.00x"
    )
    return speedup


def _read_status_kb(field):
    with open("/proc/self/status", encoding="ascii") as handle:
        for line in handle:
            if line.startswith(field):
                return int(line.split()[1])
    raise RuntimeError(f"{field} not found in /proc/self/status")


def check_memory():
    generator = torch.Generator().manual_seed(0)
    pred = torch.rand(MEM_C, MEM_M, generator=generator)
    target = torch.randint(
        0, MEM_C, (MEM_M,), generator=generator
    )
    input_bytes = pred.nelement() * pred.element_size()
    input_bytes += target.nelement() * target.element_size()

    region_overlap_score(
        pred[:, :10000], target[:10000], num_regions=MEM_C
    )
    gc.collect()

    rss_before = _read_status_kb("VmRSS")
    out = region_overlap_score(pred, target, num_regions=MEM_C)
    peak = _read_status_kb("VmHWM")
    extra_bytes = max(0, peak - rss_before) * 1024
    ratio = extra_bytes / input_bytes
    print(
        f"inputs: {input_bytes / 2**20:.1f} MiB   "
        f"peak extra: {extra_bytes / 2**20:.1f} MiB   "
        f"overhead ratio: {ratio:.3f} (limit 0.300)"
    )
    assert out.total_valid.item() == MEM_M
    assert ratio < 0.3, (
        f"peak overhead {ratio:.3f}x exceeds 0.3x of inputs"
    )
    return ratio


if __name__ == "__main__":
    if "--memory" in sys.argv:
        check_memory()
    else:
        subprocess.run(
            [sys.executable, __file__, "--memory"], check=True
        )
        check_speed()
    print("OK")
