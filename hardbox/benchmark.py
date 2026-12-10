"""Reproducible screening benchmark for the two pair engines."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
import tracemalloc
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

from .engine import ExhaustivePairFilter, SweepPairFilter
from .model import Box, Candidate, GroundTruth, ImageRecord


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    candidate_count: int
    ground_truth_count: int
    iou_threshold: float
    reference_seconds: float
    sweep_seconds: float
    speedup: float
    reference_hits: int
    sweep_hits: int
    hits_identical: bool
    reference_comparisons: int
    sweep_comparisons: int
    pair_information_bytes: int
    sweep_peak_bytes: int
    memory_ratio: float


def synthetic_image(
    candidate_count: int,
    ground_truth_count: int,
    seed: int = 7,
    image_size: int = 1024,
) -> ImageRecord:
    rng = random.Random(seed)

    def make_box() -> Box:
        x1 = rng.randrange(image_size)
        y1 = rng.randrange(image_size)
        width = rng.randrange(8, 64)
        height = rng.randrange(8, 64)
        return Box(
            float(x1),
            float(y1),
            float(min(image_size, x1 + width)),
            float(min(image_size, y1 + height)),
        )

    candidates = tuple(
        Candidate(make_box(), rng.uniform(-4.0, 4.0))
        for _ in range(candidate_count)
    )
    ground_truths = tuple(
        GroundTruth(make_box()) for _ in range(ground_truth_count)
    )
    return ImageRecord("benchmark", candidates, ground_truths)


def _best_seconds(function: Callable[[], object], repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        gc.collect()
        started = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - started)
    return best


def run_benchmark(
    candidate_count: int = 3000,
    ground_truth_count: int = 300,
    iou_threshold: float = 0.5,
    seed: int = 7,
) -> BenchmarkReport:
    image = synthetic_image(candidate_count, ground_truth_count, seed)
    exhaustive = ExhaustivePairFilter()
    sweep = SweepPairFilter()

    reference_seconds = _best_seconds(
        lambda: exhaustive.scan_candidate_gt(image, iou_threshold),
        3,
    )
    sweep_seconds = _best_seconds(
        lambda: sweep.scan_candidate_gt(image, iou_threshold),
        5,
    )
    reference_scan = exhaustive.scan_candidate_gt(image, iou_threshold)
    sweep_scan = sweep.scan_candidate_gt(image, iou_threshold)

    sweep.scan_candidate_gt(image, iou_threshold)
    gc.collect()
    tracemalloc.start()
    memory_scan = sweep.scan_candidate_gt(image, iou_threshold)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    pair_information_bytes = candidate_count * ground_truth_count * 8
    speedup = reference_seconds / sweep_seconds
    return BenchmarkReport(
        candidate_count=candidate_count,
        ground_truth_count=ground_truth_count,
        iou_threshold=iou_threshold,
        reference_seconds=reference_seconds,
        sweep_seconds=sweep_seconds,
        speedup=speedup,
        reference_hits=len(reference_scan.candidate_gt),
        sweep_hits=len(memory_scan.candidate_gt),
        hits_identical=set(reference_scan.candidate_gt)
        == set(sweep_scan.candidate_gt),
        reference_comparisons=reference_scan.comparisons,
        sweep_comparisons=memory_scan.comparisons,
        pair_information_bytes=pair_information_bytes,
        sweep_peak_bytes=peak,
        memory_ratio=peak / pair_information_bytes,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m hardbox.benchmark",
        description="Benchmark exact sparse candidate screening",
    )
    parser.add_argument("--candidates", type=int, default=3000)
    parser.add_argument("--ground-truths", type=int, default=300)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit nonzero unless speedup >= 2 and memory ratio < 0.30",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_benchmark(
        candidate_count=args.candidates,
        ground_truth_count=args.ground_truths,
        iou_threshold=args.iou,
        seed=args.seed,
    )
    print(json.dumps(asdict(report), indent=2, sort_keys=True))
    if args.strict and (
        report.speedup < 2.0
        or report.memory_ratio >= 0.30
        or not report.hits_identical
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
