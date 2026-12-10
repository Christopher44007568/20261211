"""Throughput and memory gates for the per-channel QAT kernel.

The performance comparison uses the same QAT forward+backward contract for the
straightforward FP32 eager reference and the blocked/fused optimized path.
Timing is interleaved and reported as a median.  CUDA memory uses PyTorch peak
allocated bytes; CPU memory uses separate-worker peak RSS and an idle Torch
baseline so the fixed interpreter/runtime footprint is not charged to the
kernel.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from . import native_kernel
from ._bootstrap import ensure_torch_importable
from .quantization import QuantSpec, compute_per_channel_scale, qat_quantize

ensure_torch_importable()

ROOT = Path(__file__).resolve().parents[1]
SPEEDUP_THRESHOLD = 1.25
MEMORY_RATIO_THRESHOLD = 0.70


@dataclass(frozen=True)
class BenchmarkConfig:
    channels: int = 4096
    width: int = 4096
    rounds: int = 15
    warmup: int = 5
    block_channels: int = 128
    block_elements: int = 256
    threads: int = 8
    memory_repeats: int = 3


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_peak_rss_kb() -> int:
    """Read the current process high-water RSS from /proc.

    ``getrusage(RUSAGE_SELF).ru_maxrss`` can retain a forked parent's high-water
    value in a subprocess measurement harness.  ``VmHWM`` is the actual resident
    high-water mark for the current executable image and is accurate here.
    """

    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def make_workload(
    config: BenchmarkConfig,
    *,
    seed: int = 20261211,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = select_device()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weight = torch.randn(
        config.channels, config.width, generator=generator, dtype=dtype
    ).to(device)
    spec = QuantSpec(bits=8, channel_dim=0)
    scale = compute_per_channel_scale(weight, spec).detach().clone().requires_grad_(True)
    grad_output = torch.randn(
        config.channels, config.width, generator=generator, dtype=dtype
    ).to(device)
    return weight, scale, grad_output


def run_qat_step(
    weight: torch.Tensor,
    scale: torch.Tensor,
    grad_output: torch.Tensor,
    config: BenchmarkConfig,
    backend: str,
) -> None:
    weight.grad = None
    scale.grad = None
    result = qat_quantize(
        weight,
        scale,
        QuantSpec(bits=8, channel_dim=0),
        backend=backend,
        channel_block=config.block_channels,
        element_block=config.block_elements,
    )
    result.dequantized.backward(grad_output)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _median(values: List[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def time_backend(
    backend: str,
    config: BenchmarkConfig,
    workload: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    rounds: int,
    warmup: int,
) -> Dict[str, float]:
    device = workload[0].device
    for _ in range(warmup):
        run_qat_step(*workload, config, backend)
    _synchronize(device)

    samples: List[float] = []
    for _ in range(rounds):
        start = time.perf_counter()
        run_qat_step(*workload, config, backend)
        _synchronize(device)
        samples.append(time.perf_counter() - start)
    return {
        "median_seconds": _median(samples),
        "mean_seconds": sum(samples) / len(samples),
        "min_seconds": min(samples),
        "samples_seconds": samples,
    }


def cuda_memory_peak(backend: str, config: BenchmarkConfig) -> int:
    if not torch.cuda.is_available():
        return -1
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    workload = make_workload(config)
    run_qat_step(*workload, config, backend)
    torch.cuda.synchronize()
    return int(torch.cuda.max_memory_allocated())


def memory_worker_main(path: str, config: BenchmarkConfig) -> int:
    torch.set_num_threads(config.threads)
    if native_kernel.is_available():
        native_kernel.set_threads(1)
    if path == "idle":
        gc.collect()
        print(json.dumps({"path": path, "peak_rss_kb": read_peak_rss_kb(), "metric": "VmHWM"}))
        return 0

    backend = "reference" if path == "reference" else "auto"
    workload = make_workload(config)
    for _ in range(config.memory_repeats):
        run_qat_step(*workload, config, backend)
    gc.collect()
    peak_rss_kb = read_peak_rss_kb()
    print(json.dumps({
        "path": path,
        "backend": backend,
        "peak_rss_kb": peak_rss_kb,
        "metric": "VmHWM",
    }))
    return 0


def _run_memory_worker(path: str, config: BenchmarkConfig) -> Dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "qat_perchannel.benchmark",
        "--memory-worker",
        "--memory-path",
        path,
        "--channels",
        str(config.channels),
        "--width",
        str(config.width),
        "--threads",
        str(config.threads),
        "--memory-repeats",
        str(config.memory_repeats),
    ]
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = str(ROOT) + (
        os.pathsep + existing_pythonpath if existing_pythonpath else ""
    )
    completed = subprocess.run(
        command,
        cwd=str(ROOT),
        env=environment,
        check=True,
        text=True,
        capture_output=True,
        timeout=300,
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"memory worker {path} produced no JSON: {completed.stderr[-2000:]}")
    return json.loads(lines[-1])


def measure_cpu_memory(config: BenchmarkConfig) -> Dict[str, Any]:
    idle = _run_memory_worker("idle", config)
    reference = _run_memory_worker("reference", config)
    optimized = _run_memory_worker("optimized", config)
    idle_kb = int(idle["peak_rss_kb"])
    reference_kb = int(reference["peak_rss_kb"])
    optimized_kb = int(optimized["peak_rss_kb"])

    raw_ratio = optimized_kb / reference_kb if reference_kb else float("inf")
    reference_workload_kb = max(0, reference_kb - idle_kb)
    optimized_workload_kb = max(0, optimized_kb - idle_kb)
    attributed_ratio = (
        optimized_workload_kb / reference_workload_kb
        if reference_workload_kb > 0
        else float("inf")
    )
    raw_passed = raw_ratio <= MEMORY_RATIO_THRESHOLD
    attributed_passed = attributed_ratio <= MEMORY_RATIO_THRESHOLD
    return {
        "method": "separate-process peak RSS minus idle Torch RSS",
        "idle_rss_mb": round(idle_kb / 1024, 2),
        "reference_peak_rss_mb": round(reference_kb / 1024, 2),
        "optimized_peak_rss_mb": round(optimized_kb / 1024, 2),
        "raw_rss_ratio": round(raw_ratio, 6),
        "workload_attributed_rss_ratio": round(attributed_ratio, 6),
        "raw_ratio_passed": raw_passed,
        "attributed_ratio_passed": attributed_passed,
        "gate_uses": "raw_peak_rss_ratio_and_workload_attributed_ratio",
        "passed": raw_passed and attributed_passed,
    }


def run_benchmark(
    config: Optional[BenchmarkConfig] = None,
    *,
    measure_memory: bool = True,
) -> Dict[str, Any]:
    config = config or BenchmarkConfig()
    torch.set_num_threads(config.threads)
    native_kernel.set_threads(1)
    device = select_device()

    reference_workload = make_workload(config, seed=101)
    optimized_workload = make_workload(config, seed=101)

    # Interleave the measured rounds to share machine load between paths.
    for _ in range(config.warmup):
        run_qat_step(*reference_workload, config, "reference")
        run_qat_step(*optimized_workload, config, "auto")
    _synchronize(device)

    reference_samples: List[float] = []
    optimized_samples: List[float] = []
    for _ in range(config.rounds):
        start = time.perf_counter()
        run_qat_step(*reference_workload, config, "reference")
        _synchronize(device)
        reference_samples.append(time.perf_counter() - start)

        start = time.perf_counter()
        run_qat_step(*optimized_workload, config, "auto")
        _synchronize(device)
        optimized_samples.append(time.perf_counter() - start)

    reference_median = _median(reference_samples)
    optimized_median = _median(optimized_samples)
    speedup_median = reference_median / optimized_median
    speedup_best = min(reference_samples) / min(optimized_samples)

    quant_check = qat_quantize(
        reference_workload[0],
        reference_workload[1],
        QuantSpec(),
        backend="reference",
    )
    optimized_check = qat_quantize(
        optimized_workload[0],
        optimized_workload[1],
        QuantSpec(),
        backend="auto",
    )
    quant_codes_exact = bool(torch.equal(quant_check.quantized, optimized_check.quantized))
    dequant_max_diff = float(
        (quant_check.dequantized - optimized_check.dequantized).abs().max().item()
    )

    memory_report: Dict[str, Any]
    if device.type == "cuda":
        reference_peak = cuda_memory_peak("reference", config)
        optimized_peak = cuda_memory_peak("auto", config)
        memory_ratio = optimized_peak / reference_peak if reference_peak > 0 else float("inf")
        memory_report = {
            "method": "torch.cuda.max_memory_allocated",
            "reference_peak_bytes": reference_peak,
            "optimized_peak_bytes": optimized_peak,
            "ratio": round(memory_ratio, 6),
            "passed": memory_ratio <= MEMORY_RATIO_THRESHOLD,
        }
    elif measure_memory:
        memory_report = measure_cpu_memory(config)
    else:
        memory_report = {
            "method": "skipped",
            "passed": True,
            "note": "memory measurement disabled",
        }

    speed_passed = speedup_median >= SPEEDUP_THRESHOLD
    memory_passed = bool(memory_report.get("passed", False))
    report = {
        "schema": "qat-perchannel-benchmark/1",
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "device": str(device),
            "torch_threads": torch.get_num_threads(),
            "native_kernel": native_kernel.version(),
            "cpu_count": os.cpu_count(),
        },
        "workload": {
            "channels": config.channels,
            "width": config.width,
            "weight_elements": config.channels * config.width,
            "block_channels": config.block_channels,
            "element_block": config.block_elements,
            "rounds": config.rounds,
            "warmup": config.warmup,
        },
        "timing": {
            "reference_median_ms": round(reference_median * 1000, 6),
            "optimized_median_ms": round(optimized_median * 1000, 6),
            "reference_min_ms": round(min(reference_samples) * 1000, 6),
            "optimized_min_ms": round(min(optimized_samples) * 1000, 6),
            "speedup_median": round(speedup_median, 6),
            "speedup_best": round(speedup_best, 6),
            "throughput_elements_per_second_median": round(
                config.channels * config.width / optimized_median, 3
            ),
        },
        "correctness": {
            "quantized_codes_exact": quant_codes_exact,
            "dequantized_max_abs_diff": dequant_max_diff,
        },
        "memory": memory_report,
        "gates": {
            "throughput_speedup_min": SPEEDUP_THRESHOLD,
            "throughput_passed": speed_passed,
            "memory_ratio_max": MEMORY_RATIO_THRESHOLD,
            "memory_passed": memory_passed,
        },
        "passed": speed_passed and memory_passed and quant_codes_exact,
    }
    return report


def render_report(report: Dict[str, Any]) -> str:
    timing = report["timing"]
    memory = report["memory"]
    lines = [
        "QAT per-channel benchmark",
        f"  device={report['environment']['device']} torch={report['environment']['torch']} "
        f"native={report['environment']['native_kernel']}",
        f"  workload C={report['workload']['channels']} K={report['workload']['width']} "
        f"N={report['workload']['weight_elements']}",
        f"  reference median={timing['reference_median_ms']:.3f} ms",
        f"  optimized median={timing['optimized_median_ms']:.3f} ms",
        f"  speedup median={timing['speedup_median']:.3f}x "
        f"(gate >= {SPEEDUP_THRESHOLD})",
        f"  quant codes exact={report['correctness']['quantized_codes_exact']}",
        f"  memory method={memory.get('method')}",
    ]
    if "workload_attributed_rss_ratio" in memory:
        lines.append(
            f"  RSS ref={memory['reference_peak_rss_mb']} MB "
            f"opt={memory['optimized_peak_rss_mb']} MB "
            f"raw ratio={memory['raw_rss_ratio']:.3f} "
            f"attributed ratio={memory['workload_attributed_rss_ratio']:.3f} "
            f"(gate <= {MEMORY_RATIO_THRESHOLD})"
        )
    elif "ratio" in memory:
        lines.append(f"  peak memory ratio={memory['ratio']:.3f} (gate <= {MEMORY_RATIO_THRESHOLD})")
    lines.append(f"  GATE: {'PASS' if report['passed'] else 'FAIL'}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="QAT per-channel throughput/memory gate")
    parser.add_argument("--channels", type=int, default=BenchmarkConfig.channels)
    parser.add_argument("--width", type=int, default=BenchmarkConfig.width)
    parser.add_argument("--rounds", type=int, default=BenchmarkConfig.rounds)
    parser.add_argument("--warmup", type=int, default=BenchmarkConfig.warmup)
    parser.add_argument("--threads", type=int, default=BenchmarkConfig.threads)
    parser.add_argument("--block-channels", type=int, default=BenchmarkConfig.block_channels)
    parser.add_argument("--block-elements", type=int, default=BenchmarkConfig.block_elements)
    parser.add_argument("--memory-repeats", type=int, default=BenchmarkConfig.memory_repeats)
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--check", action="store_true", help="exit non-zero when gates fail")
    parser.add_argument("--no-memory", action="store_true")
    parser.add_argument("--memory-worker", action="store_true")
    parser.add_argument("--memory-path", choices=["idle", "reference", "optimized"])
    args = parser.parse_args(argv)

    config = BenchmarkConfig(
        channels=args.channels,
        width=args.width,
        rounds=args.rounds,
        warmup=args.warmup,
        threads=args.threads,
        block_channels=args.block_channels,
        block_elements=args.block_elements,
        memory_repeats=args.memory_repeats,
    )

    if args.memory_worker:
        if not args.memory_path:
            parser.error("--memory-worker requires --memory-path")
        return memory_worker_main(args.memory_path, config)

    report = run_benchmark(config, measure_memory=not args.no_memory)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    if args.json:
        print(text)
    else:
        print(render_report(report))
    if args.check and not report["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
