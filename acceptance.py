#!/usr/bin/env python3
"""Hard acceptance gates for the sparse embedding-bag delivery.

The script is intentionally standard-library only.  It writes
``artifacts/acceptance-report.json`` and exits nonzero when any contract gate
fails.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import time
from array import array
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from sparse_embedding_bag import (  # noqa: E402
    DenseEmbeddingBagReference,
    SparseEmbeddingBagLayer,
    split_into_shards,
    seed_layer_from_reference,
)
from sparse_embedding_bag.native_backend import native_available  # noqa: E402


CHECKS: list[dict] = []
STARTED = time.perf_counter()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def record(name: str, passed: bool, detail: str, **metrics) -> dict:
    check = {
        "name": name,
        "passed": bool(passed),
        "detail": detail,
        "metrics": metrics,
    }
    CHECKS.append(check)
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}: {detail}", flush=True)
    return check


def run_command(arguments: list[str], timeout: int = 240, extra_env: dict | None = None):
    env = os.environ.copy()
    site_packages = Path("/home/hj/.local/lib/python3.12/site-packages")
    if site_packages.is_dir():
        old_path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(site_packages) + (
            os.pathsep + old_path if old_path else ""
        )
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        arguments,
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def relative_error(actual: float, expected: float) -> float:
    return abs(float(actual) - float(expected)) / max(1e-12, abs(float(expected)))


def assert_values_match(actual, expected, rtol: float = 1e-10, atol: float = 1e-12) -> float:
    actual_values = list(actual)
    expected_values = list(expected)
    if len(actual_values) != len(expected_values):
        raise AssertionError(
            f"length mismatch: {len(actual_values)} != {len(expected_values)}"
        )
    worst = 0.0
    for index, (actual_value, expected_value) in enumerate(
        zip(actual_values, expected_values)
    ):
        error = relative_error(actual_value, expected_value)
        absolute_error = abs(float(actual_value) - float(expected_value))
        threshold = atol + rtol * max(abs(float(expected_value)), abs(float(actual_value)))
        if absolute_error > threshold and error > rtol:
            raise AssertionError(
                f"index {index}: actual={actual_value!r} expected={expected_value!r} "
                f"rel={error:.3e} abs={absolute_error:.3e}"
            )
        worst = max(worst, error)
    return worst


def build_native_kernel() -> bool:
    result = run_command(["make", "-C", str(ROOT / "native"), "all"], timeout=120)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        return False
    return native_available()


def check_unit_tests() -> None:
    result = run_command(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        timeout=240,
    )
    output = result.stdout + result.stderr
    log_path = ARTIFACTS / "acceptance-unittest.log"
    log_path.write_text(output, encoding="utf-8")
    test_count = 0
    for line in output.splitlines():
        if line.startswith("Ran "):
            try:
                test_count = int(line.split()[1])
            except (IndexError, ValueError):
                pass
    passed = result.returncode == 0 and "OK" in output
    record(
        "unittest-suite",
        passed,
        f"{test_count} tests discovered; exit code {result.returncode}; log {log_path.name}",
        returncode=result.returncode,
        test_count=test_count,
        log=str(log_path.relative_to(ROOT)),
    )


def check_handbuilt_contract() -> None:
    dim = 5
    ids = [3, 3, 7, -1, None, 3, 0, 7, 9, -1, 12, 3, 7]
    offsets = [0, 0, 5, 5, 10, 13]
    rng = random.Random(20261211)
    grad_output = [
        [rng.uniform(-1.5, 1.5) for _ in range(dim)]
        for _ in range(len(offsets) - 1)
    ]
    expected_counts = {0: 1, 3: 4, 7: 3, 9: 1, 12: 1}

    reference = DenseEmbeddingBagReference(
        vocab_size=24, dim=dim, dtype="d", seed=20261211, initial_scale=0.15
    )
    layer = SparseEmbeddingBagLayer(
        dim,
        dtype="d",
        backend="inline",
        slot_hasher=lambda feature_id, capacity: 0,
    )
    seed_layer_from_reference(layer, reference, ids)

    result = layer.train_batch(
        ids,
        offsets,
        grad_output,
        lr=0.03,
        mode="mean",
        num_shards=3,
        return_gradients=True,
    )
    reference_outputs = reference.train_batch(
        ids, offsets, grad_output, lr=0.03, mode="mean"
    )

    worst_output = assert_values_match(result.outputs, reference_outputs, 1e-12, 1e-12)
    for feature_id, expected_count in expected_counts.items():
        actual_count = result.count_for_id(feature_id)
        if actual_count != expected_count or reference.counts[feature_id] != expected_count:
            raise AssertionError(
                f"count mismatch for {feature_id}: sparse={actual_count} "
                f"dense={reference.counts[feature_id]} expected={expected_count}"
            )
        assert_values_match(
            result.gradient_for_id(feature_id),
            reference.gradient_row(feature_id),
            1e-12,
            1e-12,
        )
        assert_values_match(
            result.parameter_for_id(feature_id),
            reference.parameter_row(feature_id),
            1e-12,
            1e-12,
        )

    for absent_id in (1, 2, 4, 5, 6, 8, 10, 11, 13, 23):
        if layer.table.row_for(absent_id) != -1 or result.count_for_id(absent_id) != 0:
            raise AssertionError(f"absent ID {absent_id} received state")

    if list(result.outputs[:dim]) != [0.0] * dim:
        raise AssertionError("first empty bag output is nonzero")
    if list(result.outputs[2 * dim : 3 * dim]) != [0.0] * dim:
        raise AssertionError("second empty bag output is nonzero")
    if layer.table.probe_steps <= 0:
        raise AssertionError("forced collision did not exercise probing")

    empty_layer = SparseEmbeddingBagLayer(dim, dtype="f")
    empty_result = empty_layer.train_batch(
        [-1, None, -1], [0, 0, 3], [[0.0] * dim, [1.0, 2.0, 3.0, 4.0] + [0.0] * (dim - 4)],
        lr=0.1,
        mode="sum",
    )
    if empty_layer.table.size != 0 or len(empty_result.gradients) != 0:
        raise AssertionError("all-missing batch created an ID update")
    if any(value != 0.0 for value in empty_result.outputs):
        raise AssertionError("all-missing output is nonzero")

    record(
        "handbuilt-collision-empty-missing",
        True,
        "forced one-slot collision chain, duplicate IDs, two empty bags, and "
        "None/-1 missing match float64 dense oracle exactly",
        unique_ids=layer.table.size,
        forced_probe_steps=layer.table.probe_steps,
        worst_output_relative_error=worst_output,
        expected_counts=expected_counts,
    )


def check_randomized_parity() -> None:
    rng = random.Random(500820261211)
    configs = [
        ("inline", 1, 1),
        ("thread", 4, 2),
        ("process", 2, 3),
        ("process", 4, 4),
    ]
    compared_bags = 0
    compared_ids = 0
    worst_gradient_error = 0.0

    for case in range(8):
        dim = rng.choice([1, 2, 4, 8, 16])
        bag_count = rng.randint(1, 28)
        vocab_size = rng.choice([16, 64, 128, 256])
        mode = rng.choice(["sum", "mean"])
        use_weights = rng.random() < 0.45

        ids: list[int] = []
        offsets = [0]
        weights: list[float] = []
        for _bag in range(bag_count):
            length = 0 if rng.random() < 0.12 else rng.randint(0, 12)
            for _position in range(length):
                if rng.random() < 0.08:
                    ids.append(-1)
                else:
                    ids.append(rng.randrange(vocab_size))
                weights.append(rng.uniform(0.25, 2.5))
            offsets.append(len(ids))

        grad_rows = [
            [rng.uniform(-2.0, 2.0) for _dimension in range(dim)]
            for _bag in range(bag_count)
        ]
        grad_flat = array("d", (value for row in grad_rows for value in row))
        learning_rate = 0.01 if case % 2 == 0 else None

        initial_reference = DenseEmbeddingBagReference(
            vocab_size, dim, dtype="d", seed=10_000 + case, initial_scale=0.2
        )
        oracle = DenseEmbeddingBagReference(
            vocab_size, dim, dtype="d", seed=10_000 + case, initial_scale=0.2
        )
        oracle.train_batch(
            ids,
            offsets,
            grad_rows,
            lr=learning_rate,
            weights=weights if use_weights else None,
            mode=mode,
        )

        observed_ids = sorted({feature_id for feature_id in ids if feature_id != -1})
        shard_count = rng.choice([1, 2, 4, 8])

        for backend, worker_count, seed_offset in configs:
            layer = SparseEmbeddingBagLayer(
                dim,
                dtype="d",
                backend=backend,
                num_workers=worker_count,
                seed=seed_offset + case,
            )
            seed_layer_from_reference(layer, initial_reference, ids)
            data = layer.prepare_batch(
                ids,
                offsets,
                weights=weights if use_weights else None,
                mode=mode,
            )
            shards = split_into_shards(data, grad_flat, dim, shard_count)
            rng.shuffle(shards)
            result = layer.train_shards(
                shards,
                lr=learning_rate,
                return_gradients=True,
            )

            assert_values_match(
                result.outputs,
                oracle.outputs,
                rtol=1e-10,
                atol=1e-12,
            )
            for feature_id in observed_ids:
                sparse_count = result.count_for_id(feature_id)
                dense_count = int(oracle.counts[feature_id])
                if sparse_count != dense_count:
                    raise AssertionError(
                        f"case {case} {backend}: count {feature_id} "
                        f"sparse={sparse_count} dense={dense_count}"
                    )
                gradient_error = assert_values_match(
                    result.gradient_for_id(feature_id),
                    oracle.gradient_row(feature_id),
                    rtol=1e-10,
                    atol=1e-12,
                )
                worst_gradient_error = max(worst_gradient_error, gradient_error)
                if learning_rate is not None:
                    parameter_error = assert_values_match(
                        result.parameter_for_id(feature_id),
                        oracle.parameter_row(feature_id),
                        rtol=1e-10,
                        atol=1e-12,
                    )
                    worst_gradient_error = max(worst_gradient_error, parameter_error)
                compared_ids += 1
            compared_bags += bag_count

    record(
        "randomized-multiworker-dense-parity",
        True,
        "8 seeded ragged cases x inline/thread/process backends and shuffled "
        "shard orders match float64 counts, gradients, and SGD parameters",
        cases=8,
        backend_configs=len(configs),
        compared_bag_invocations=compared_bags,
        compared_id_invocations=compared_ids,
        worst_relative_error=worst_gradient_error,
    )


def check_float32_multistep() -> None:
    dim = 16
    vocab_size = 128
    steps = 5
    rng = random.Random(31415926)
    batches = []
    all_ids = []

    for _step in range(steps):
        bag_count = 40
        ids: list[int] = []
        offsets = [0]
        for bag in range(bag_count):
            length = 0 if bag % 9 == 0 else rng.randint(1, 10)
            for _position in range(length):
                if rng.random() < 0.07:
                    ids.append(-1)
                else:
                    ids.append(rng.randrange(vocab_size))
            offsets.append(len(ids))
        grad_output = [
            [rng.uniform(-1.0, 1.0) for _dimension in range(dim)]
            for _bag in range(bag_count)
        ]
        batches.append((ids, offsets, grad_output))
        all_ids.extend(ids)

    reference = DenseEmbeddingBagReference(
        vocab_size, dim, dtype="f", seed=271828, initial_scale=0.2
    )
    layer = SparseEmbeddingBagLayer(
        dim, dtype="f", backend="process", num_workers=4, initial_capacity=256
    )
    seed_layer_from_reference(layer, reference, all_ids)

    worst_parameter_error = 0.0
    worst_output_error = 0.0
    for step, (ids, offsets, grad_output) in enumerate(batches):
        result = layer.train_batch(
            ids,
            offsets,
            grad_output,
            lr=0.01,
            mode="mean",
            num_shards=8,
            return_gradients=True,
        )
        reference_outputs = reference.train_batch(
            ids, offsets, grad_output, lr=0.01, mode="mean"
        )
        worst_output_error = max(
            worst_output_error,
            assert_values_match(result.outputs, reference_outputs, 1e-7, 1e-9),
        )
        for feature_id in range(vocab_size):
            if int(reference.counts[feature_id]) != result.count_for_id(feature_id):
                raise AssertionError(
                    f"step {step}: cumulative count mismatch for {feature_id}"
                )
        observed = {int(value) for value in ids if value != -1}
        for feature_id in observed:
            error = assert_values_match(
                result.parameter_for_id(feature_id),
                reference.parameter_row(feature_id),
                rtol=1e-6,
                atol=1e-10,
            )
            worst_parameter_error = max(worst_parameter_error, error)

    passed = worst_parameter_error < 1e-6
    record(
        "float32-five-step-parameter-tolerance",
        passed,
        f"5 process-worker mean-bag steps; worst parameter relative error "
        f"{worst_parameter_error:.3e} (limit 1e-6)",
        steps=steps,
        dim=dim,
        vocab_size=vocab_size,
        worst_parameter_relative_error=worst_parameter_error,
        worst_output_relative_error=worst_output_error,
        required_parameter_relative_error=1e-6,
    )


def check_memory() -> None:
    layer = SparseEmbeddingBagLayer(dim=16, dtype="f", initial_capacity=64)
    unique_count = 12_000
    for feature_id in range(unique_count):
        layer.table.insert(1_000_000 + feature_id)
    report = layer.memory_report()
    passed = report["overhead_ratio"] <= 1.4
    record(
        "compact-exact-table-memory",
        passed,
        f"dim=16 float32, {unique_count} exact IDs: compact table / embedding "
        f"payload = {report['overhead_ratio']:.4f} (limit 1.4)",
        **report,
        required_ratio=1.4,
    )


def check_performance() -> None:
    output_path = ARTIFACTS / "benchmark-acceptance.json"
    result = run_command(
        [
            sys.executable,
            str(ROOT / "bench" / "benchmark.py"),
            "--iters",
            "5",
            "--warmup",
            "2",
            "--output",
            str(output_path),
        ],
        timeout=240,
    )
    log_path = ARTIFACTS / "acceptance-benchmark.log"
    log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
    if not output_path.is_file():
        record(
            "throughput-and-memory-gates",
            False,
            "benchmark did not write a report",
            returncode=result.returncode,
            log=str(log_path.relative_to(ROOT)),
        )
        return

    report = json.loads(output_path.read_text(encoding="utf-8"))
    timing = report["timing"]
    memory = report["memory"]
    speedup = float(timing["speedup_dense_over_sparse"])
    ratio = float(memory["compact_storage_ratio"])
    passed = speedup >= 2.0 and ratio <= 1.4 and report.get("status") == "pass"
    record(
        "throughput-and-memory-gates",
        passed,
        f"process-native sparse/dense speedup={speedup:.3f}x (required >=2.0); "
        f"compact ratio={ratio:.4f} (limit <=1.4)",
        speedup=speedup,
        required_speedup=2.0,
        sparse_bags_per_second=timing["sparse_bags_per_second"],
        dense_bags_per_second=timing["dense_bags_per_second"],
        sparse_per_step_seconds=timing["sparse_per_step_seconds"],
        dense_per_step_seconds=timing["dense_per_step_seconds"],
        compact_storage_ratio=ratio,
        required_compact_ratio=1.4,
        benchmark_report=str(output_path.relative_to(ROOT)),
        benchmark_log=str(log_path.relative_to(ROOT)),
    )


def write_report() -> dict:
    passed_count = sum(1 for check in CHECKS if check["passed"])
    report = {
        "tool": "sparse-embedding-bag-acceptance",
        "started_at": datetime.fromtimestamp(STARTED, timezone.utc).isoformat(),
        "finished_at": utc_now(),
        "elapsed_seconds": time.perf_counter() - STARTED,
        "all_passed": passed_count == len(CHECKS),
        "check_count": len(CHECKS),
        "passed_count": passed_count,
        "native_kernel_available": native_available(),
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "checks": CHECKS,
    }
    (ARTIFACTS / "acceptance-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "acceptance-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    benchmark_report = ARTIFACTS / "benchmark-acceptance.json"
    if benchmark_report.is_file():
        shutil.copyfile(
            benchmark_report,
            reports_dir / "benchmark-report.json",
        )
    return report


def main() -> int:
    native_built = build_native_kernel()
    record(
        "native-exact-kernel",
        native_built,
        "C++17 ctypes kernel built and loaded; Python exact kernel remains the "
        "fallback and forced-collision path",
        library=str(ROOT / "sparse_embedding_bag" / "native" / "libseb.so"),
    )

    check_unit_tests()
    check_handbuilt_contract()
    check_randomized_parity()
    check_float32_multistep()
    check_memory()
    check_performance()

    report = write_report()
    print(
        f"\nAcceptance {report['passed_count']}/{report['check_count']} checks passed "
        f"in {report['elapsed_seconds']:.1f}s",
        flush=True,
    )
    print(f"Report: {ARTIFACTS / 'acceptance-report.json'}", flush=True)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
