"""Paired throughput and peak-memory gates for the sharded FP16 path."""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from .layer import FP16SingleWorkerLinear, MultiWorkerLowPrecisionLinear

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_PATH = ROOT / "artifacts" / "acceptance-benchmark.json"

SPEEDUP_GATE = 1.8
MEMORY_OVERHEAD_GATE = 0.20


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError("percentile requires values")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(quantile * (len(ordered) - 1)))))
    return ordered[index]


def _read_vm_hwm_kb() -> int:
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def memory_probe_current(
    impl: str,
    *,
    m: int,
    k: int,
    n: int,
    workers: int,
    torch_threads: int,
    control_threads: int,
    warmup: int = 2,
    iterations: int = 5,
) -> dict[str, int | str | bool]:
    """Measure peak resident memory for one implementation in a fresh process."""
    torch.manual_seed(20261211)
    if impl == "fp16_control":
        torch.set_num_threads(control_threads)
        model = FP16SingleWorkerLinear(k, n)
        x = torch.randn((m, k), dtype=torch.float16)

        def step() -> torch.Tensor:
            return model(x)

    elif impl == "mw_lp":
        torch.set_num_threads(torch_threads)
        model = MultiWorkerLowPrecisionLinear(
            k,
            n,
            num_workers=workers,
            dtype=torch.bfloat16,
            accumulation_dtype=torch.bfloat16,
            output_dtype=torch.bfloat16,
            torch_threads=torch_threads,
        ).to(torch.bfloat16)
        x = torch.randn((m, k), dtype=torch.bfloat16)

        def step() -> torch.Tensor:
            return model(x)

    else:
        raise ValueError(f"unknown memory implementation: {impl}")

    with torch.no_grad():
        for _ in range(warmup):
            output = step()
        for _ in range(iterations):
            output = step()
        finite = bool(torch.isfinite(output).all().item())

    return {
        "impl": impl,
        "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "vm_hwm_kb": _read_vm_hwm_kb(),
        "finite": finite,
        "m": m,
        "k": k,
        "n": n,
    }


def _run_memory_child(impl: str, args: argparse.Namespace) -> dict:
    command = [
        sys.executable,
        "-m",
        "mw_lp_matmul",
        "--memory-only",
        "--impl",
        impl,
        "--m",
        str(args.m),
        "--k",
        str(args.k),
        "--n",
        str(args.n),
        "--workers",
        str(args.workers),
        "--torch-threads",
        str(args.torch_threads),
        "--control-threads",
        str(args.control_threads),
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    # Worker pools create several threads.  Limiting glibc arenas makes the
    # resident-set peak comparable across worker counts and avoids fragmentation
    # from thread-local malloc pools.  The same setting is applied to control
    # and candidate child processes.
    environment["MALLOC_ARENA_MAX"] = "2"
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=240,
    )
    for line in reversed(completed.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"memory child for {impl} returned no JSON: {completed.stdout[-500:]}")


@dataclass
class BenchmarkReport:
    workload: dict
    warmup_iterations: int
    measured_iterations: int
    control_median_ms: float
    candidate_median_ms: float
    speedup_median_times: float
    pair_speedup_median: float
    pair_speedup_p10: float
    memory_control_peak_kb: int | None
    memory_candidate_peak_kb: int | None
    memory_ratio: float | None
    control_finite: bool
    candidate_finite: bool
    gates: dict[str, bool] = field(default_factory=dict)
    passed: bool = False

    def render(self) -> str:
        workload = self.workload
        lines = [
            "Multi-worker low-precision matmul acceptance",
            (
                f"workload: M={workload['m']} K={workload['k']} N={workload['n']} "
                f"(equivalent continuous batch {workload['batch_size']}x{workload['seq_len']})"
            ),
            f"workers={workload['workers']}, candidate_torch_threads={workload['torch_threads']}, "
            f"fp16_control_threads={workload['control_threads']}",
            f"FP16 control median: {self.control_median_ms:.3f} ms",
            f"MW-LP candidate median: {self.candidate_median_ms:.3f} ms",
            f"median-time speedup: {self.speedup_median_times:.3f}x",
            f"paired speedup median/P10: {self.pair_speedup_median:.3f}x / {self.pair_speedup_p10:.3f}x",
        ]
        if self.memory_ratio is not None:
            overhead = (self.memory_ratio - 1.0) * 100.0
            lines.append(
                f"peak VmHWM control/candidate: {self.memory_control_peak_kb} / "
                f"{self.memory_candidate_peak_kb} KiB, ratio={self.memory_ratio:.4f} "
                f"(overhead {overhead:+.2f}%)"
            )
        for name, ok in self.gates.items():
            lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}")
        lines.append("RESULT: " + ("PASS" if self.passed else "FAIL"))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return asdict(self)


def run_benchmark(
    *,
    warmup_iterations: int = 10,
    measured_iterations: int = 30,
    workers: int = 8,
    torch_threads: int = 1,
    control_threads: int | None = None,
    memory_samples: int = 3,
    run_memory: bool = True,
    m: int = 8192,
    k: int = 1024,
    n: int = 1024,
    seed: int = 20261211,
) -> BenchmarkReport:
    if control_threads is None:
        control_threads = max(1, min(8, os.cpu_count() or 8))
    if measured_iterations < 5:
        raise ValueError("measured_iterations must be at least 5 for a stable median")

    torch.manual_seed(seed)
    torch.set_num_threads(control_threads)

    control_model = FP16SingleWorkerLinear(k, n)
    candidate_model = MultiWorkerLowPrecisionLinear(
        k,
        n,
        num_workers=workers,
        dtype=torch.bfloat16,
        accumulation_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        torch_threads=torch_threads,
    ).to(torch.bfloat16)
    with torch.no_grad():
        candidate_model.weight.copy_(control_model.weight.float())
        if candidate_model.bias is not None and control_model.bias is not None:
            candidate_model.bias.copy_(control_model.bias.float())

    control_x = torch.randn((m, k), dtype=torch.float16)
    candidate_x = control_x.to(torch.bfloat16)

    def run_control() -> torch.Tensor:
        with torch.no_grad():
            return control_model(control_x)

    def run_candidate() -> torch.Tensor:
        with torch.no_grad():
            return candidate_model(candidate_x)

    for _ in range(warmup_iterations):
        control_output = run_control()
        candidate_output = run_candidate()

    control_times: list[float] = []
    candidate_times: list[float] = []
    pair_speedups: list[float] = []

    for iteration in range(measured_iterations):
        if iteration % 2 == 0:
            first, second = run_control, run_candidate
            first_output_ref = "control"
        else:
            first, second = run_candidate, run_control
            first_output_ref = "candidate"

        start = time.perf_counter()
        first_output = first()
        first_ms = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        second_output = second()
        second_ms = (time.perf_counter() - start) * 1000.0

        if first_output_ref == "control":
            control_ms, candidate_ms = first_ms, second_ms
            control_output, candidate_output = first_output, second_output
        else:
            candidate_ms, control_ms = first_ms, second_ms
            candidate_output, control_output = first_output, second_output

        control_times.append(control_ms)
        candidate_times.append(candidate_ms)
        pair_speedups.append(control_ms / candidate_ms)

    control_median = statistics.median(control_times)
    candidate_median = statistics.median(candidate_times)
    pair_median = statistics.median(pair_speedups)
    pair_p10 = percentile(pair_speedups, 0.10)
    median_time_speedup = control_median / candidate_median

    control_finite = bool(torch.isfinite(control_output).all().item())
    candidate_finite = bool(torch.isfinite(candidate_output).all().item())

    memory_control_peak_median: int | None = None
    memory_candidate_peak_median: int | None = None
    memory_ratio: float | None = None
    memory_passed = True
    if run_memory and memory_samples > 0:
        class MemoryArgs:
            pass

        memory_args = argparse.Namespace(
            m=m,
            k=k,
            n=n,
            workers=workers,
            torch_threads=torch_threads,
            control_threads=control_threads,
        )
        control_peaks: list[int] = []
        candidate_peaks: list[int] = []
        for _ in range(memory_samples):
            control_child = _run_memory_child("fp16_control", memory_args)
            candidate_child = _run_memory_child("mw_lp", memory_args)
            control_peak = int(control_child.get("vm_hwm_kb") or control_child["peak_rss_kb"])
            candidate_peak = int(candidate_child.get("vm_hwm_kb") or candidate_child["peak_rss_kb"])
            control_peaks.append(control_peak)
            candidate_peaks.append(candidate_peak)
        memory_control_peak_median = int(statistics.median(control_peaks))
        memory_candidate_peak_median = int(statistics.median(candidate_peaks))
        memory_ratio = memory_candidate_peak_median / memory_control_peak_median
        memory_passed = memory_ratio < 1.0 + MEMORY_OVERHEAD_GATE

    throughput_passed = pair_median >= SPEEDUP_GATE
    finite_passed = control_finite and candidate_finite
    gates = {
        "throughput_speedup_ge_1.8x": throughput_passed,
        "memory_peak_overhead_lt_20pct": memory_passed,
        "outputs_finite": finite_passed,
    }
    passed = all(gates.values())

    report = BenchmarkReport(
        workload={
            "m": m,
            "k": k,
            "n": n,
            "batch_size": m // 128 if m % 128 == 0 else 1,
            "seq_len": 128 if m % 128 == 0 else m,
            "workers": workers,
            "torch_threads": torch_threads,
            "control_threads": control_threads,
            "precision": "bf16_native_row_sharded_direct_output",
        },
        warmup_iterations=warmup_iterations,
        measured_iterations=measured_iterations,
        control_median_ms=control_median,
        candidate_median_ms=candidate_median,
        speedup_median_times=median_time_speedup,
        pair_speedup_median=pair_median,
        pair_speedup_p10=pair_p10,
        memory_control_peak_kb=memory_control_peak_median,
        memory_candidate_peak_kb=memory_candidate_peak_median,
        memory_ratio=memory_ratio,
        control_finite=control_finite,
        candidate_finite=candidate_finite,
        gates=gates,
        passed=passed,
    )

    candidate_model.close()
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-worker low-precision matmul gate")
    parser.add_argument("--memory-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--impl", choices=["fp16_control", "mw_lp"], default="mw_lp")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument("--write-artifact", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--control-threads", type=int, default=8)
    parser.add_argument("--memory-samples", type=int, default=3)
    parser.add_argument("--m", type=int, default=8192)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--n", type=int, default=1024)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.memory_only:
        result = memory_probe_current(
            args.impl,
            m=args.m,
            k=args.k,
            n=args.n,
            workers=args.workers,
            torch_threads=args.torch_threads,
            control_threads=args.control_threads,
        )
        print(json.dumps(result, ensure_ascii=False))
        return 0

    report = run_benchmark(
        warmup_iterations=args.warmup,
        measured_iterations=args.iterations,
        workers=args.workers,
        torch_threads=args.torch_threads,
        control_threads=args.control_threads,
        memory_samples=args.memory_samples,
        m=args.m,
        k=args.k,
        n=args.n,
    )
    if args.write_artifact:
        ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        ARTIFACT_PATH.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.render())
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
