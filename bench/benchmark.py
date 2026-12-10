"""Throughput and temporary-memory benchmark for the fused SiLU+residual kernel.

The reference path is the step-by-step implementation that an inference
frontend would otherwise issue: sigmoid, multiply and add, each with its own
kernel launch and intermediate tensor.
"""

from __future__ import annotations

import argparse
import time

import torch

from fused_silu_residual import fused_silu_residual


def stepwise(x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x) + residual


def time_cuda(fn, *args, repeats: int = 100, warmup: int = 20):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn(*args)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def time_cpu(fn, *args, repeats: int = 100, warmup: int = 30):
    for _ in range(warmup):
        fn(*args)
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn(*args)
    return (time.perf_counter() - t0) / repeats * 1000.0


def benchmark(shape, dtype, device, strided=False):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=dtype, device=device) * 2.0
    r = torch.randn(shape, dtype=dtype, device=device)
    if strided:
        x = torch.empty(shape[0], shape[1] * 2, dtype=dtype, device=device)[..., ::2].copy_(x)
        r = torch.empty(shape[0], shape[1] * 2, dtype=dtype, device=device)[..., ::2].copy_(r)

    numel = x.numel()
    element_bytes = x.element_size()
    io_bytes = (2 * numel + numel) * element_bytes

    if device == "cuda":
        baseline_ms = time_cuda(stepwise, x, r)
        fused_ms = time_cuda(fused_silu_residual, x, r)
        output_bytes = numel * element_bytes
        input_bytes = 2 * numel * element_bytes

        # Isolate the allocation made by a single fused call. The output tensor
        # is expected to be the only new storage; scratch is anything beyond it.
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        y = fused_silu_residual(x, r)
        torch.cuda.synchronize()
        after = torch.cuda.memory_allocated()
        scratch_bytes = max(0, after - before - output_bytes)
        del y
    else:
        baseline_ms = time_cpu(stepwise, x, r)
        fused_ms = time_cpu(fused_silu_residual, x, r)
        scratch_bytes = 0
        output_bytes = numel * element_bytes
        input_bytes = 2 * numel * element_bytes

    speedup = baseline_ms / fused_ms
    scratch_ratio = scratch_bytes / (input_bytes + output_bytes)

    print(f"device={device} dtype={dtype} shape={tuple(shape)} strided={strided}")
    print(f"  stepwise: {baseline_ms:.4f} ms   fused: {fused_ms:.4f} ms")
    print(f"  speedup : {speedup:.2f}x  (target >= 6.00x)")
    if device == "cuda":
        print(f"  scratch : {scratch_bytes} bytes = {scratch_ratio * 100:.3f}% "
              f"of input+output (target < 20%)")
    print(f"  traffic : {io_bytes / 1e6:.2f} MB logical read+write per call")
    return speedup, scratch_ratio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", type=int, nargs=2, default=(4096, 4096))
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float16")
    parser.add_argument("--strided", action="store_true")
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # One warm-up call initializes thread pools and caching allocators. The
    # three reported measurements are then independent timed invocations.
    x = torch.randn(args.shape, dtype=dtype, device=device) * 2.0
    r = torch.randn_like(x)
    if device == "cuda":
        time_cuda(fused_silu_residual, x, r, repeats=20, warmup=10)
        time_cuda(stepwise, x, r, repeats=20, warmup=10)
    else:
        time_cpu(fused_silu_residual, x, r, repeats=20, warmup=10)
        time_cpu(stepwise, x, r, repeats=20, warmup=10)

    speedups = []
    for run in range(3):
        speedup, scratch_ratio = benchmark(
            args.shape, dtype, device, args.strided)
        speedups.append(speedup)
        print()
    print(f"three independent speedups: "
          f"{', '.join(f'{s:.2f}x' for s in speedups)}")
    print(f"minimum speedup: {min(speedups):.2f}x (target >= 6.00x)")


if __name__ == "__main__":
    main()
