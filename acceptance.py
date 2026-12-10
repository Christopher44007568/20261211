#!/usr/bin/env python3
"""End-to-end acceptance gate for the blockprecond delivery."""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SITE = Path("/home/hj/.local/lib/python3.12/site-packages")
for path in (str(SITE), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

import blockprecond as bp  # noqa: E402
from blockprecond._native import kernel_available  # noqa: E402
from blockprecond.benchmark import benchmark_step  # noqa: E402
from blockprecond.checkpoint import load_optimizer_checkpoint, save_optimizer_checkpoint  # noqa: E402
from blockprecond.layout import contiguous_layout  # noqa: E402
from blockprecond.matrix import BlockPreconditioner  # noqa: E402
from blockprecond.runtime import ShardRecoveryError, ShardRuntime  # noqa: E402
from blockprecond.sparse import dense_to_sparse_shards, collect_sparse_shards  # noqa: E402
from blockprecond.trajectory import (  # noqa: E402
    BlockQuadraticProblem,
    run_high_precision_oracle,
    run_package_trajectory,
    trace_max_abs_error,
)

ARTIFACTS = ROOT / "artifacts"
RECOVERY_DIR = ARTIFACTS / "recovery"
RECOVERY_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_GATE = 1e-5
TIGHT_NUMERIC_GATE = 1e-8
PERFORMANCE_RATIO_LIMIT = 1.3
STATE_RATIO_LIMIT = 1.5

CHECKS: list[dict] = []
REPORTS: dict[str, dict] = {}


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=json_default)
        + "\n",
        encoding="utf-8",
    )


def record(name: str, category: str, function):
    started = time.perf_counter()
    try:
        metrics = function() or {}
        check = {
            "name": name,
            "category": category,
            "passed": True,
            "duration_seconds": time.perf_counter() - started,
            "metrics": metrics,
            "error": None,
        }
        print(f"PASS {name} ({check['duration_seconds']:.3f}s)")
    except Exception as exc:  # noqa: BLE001 - acceptance should collect every failure
        check = {
            "name": name,
            "category": category,
            "passed": False,
            "duration_seconds": time.perf_counter() - started,
            "metrics": {},
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        print(f"FAIL {name}: {check['error']}")
    CHECKS.append(check)
    return check


def check_layout_contract() -> dict:
    layout = contiguous_layout(4096, node_count=4, block_size=2)
    layout.validate_partition()
    assert layout.num_blocks == 2048
    assert layout.block_sizes[0] == 2
    assert layout.ends[-1] == 4096
    assert len(layout.owners) == layout.num_blocks
    return {
        "n_params": layout.n_params,
        "num_blocks": layout.num_blocks,
        "node_count": layout.node_count,
        "fingerprint": layout.fingerprint(),
        "partition_valid": True,
    }


def check_state_budget() -> dict:
    cases = []
    for n_params in (2048, 16384, 1_048_576):
        layout = contiguous_layout(n_params, node_count=4)
        matrix = BlockPreconditioner(layout)
        runtime = ShardRuntime(layout, matrix)
        aliases = []
        for node_id in runtime.node_ids:
            node = runtime.nodes[node_id]
            aliases.append(bool(np.shares_memory(node.shard_packed, matrix.packed)))
        ratio = matrix.state_ratio
        assert ratio <= STATE_RATIO_LIMIT + 1e-12
        assert all(aliases)
        cases.append(
            {
                "n_params": n_params,
                "state_elements": matrix.state_elements,
                "state_ratio": ratio,
                "active_shards_alias_canonical_state": all(aliases),
                "recovery_journal_elements": sum(
                    snapshot["packed"].size for snapshot in runtime.committed.values()
                ),
            }
        )
    report = {"limit": STATE_RATIO_LIMIT, "cases": cases}
    write_json(ARTIFACTS / "state-report.json", report)
    REPORTS["state"] = report
    return report


def check_kernel_parity() -> dict:
    rng = np.random.default_rng(20261211)
    block_count = 512
    packed = np.empty((block_count, 3), dtype=np.float64)
    packed[:, 0] = rng.uniform(0.7, 2.6, block_count)
    packed[:, 2] = rng.uniform(0.7, 2.6, block_count)
    packed[:, 1] = rng.uniform(-0.35, 0.35, block_count) * np.minimum(
        packed[:, 0], packed[:, 2]
    )
    gradient = rng.normal(size=2 * block_count)
    expected = np.empty(2 * block_count, dtype=np.float64)
    for block in range(block_count):
        matrix = np.array(
            [
                [packed[block, 0], packed[block, 1]],
                [packed[block, 1], packed[block, 2]],
            ],
            dtype=np.float64,
        )
        expected[2 * block : 2 * block + 2] = np.linalg.solve(
            matrix, -gradient[2 * block : 2 * block + 2]
        )

    numpy_direction = np.empty_like(gradient)
    BlockPreconditioner._numpy_update_2x2(
        BlockPreconditioner(contiguous_layout(2 * block_count)),
        packed,
        gradient,
        np.zeros_like(gradient),
        1.0,
        numpy_direction,
    )
    numpy_error = float(np.max(np.abs(numpy_direction - expected)))

    native_error = None
    if kernel_available():
        from blockprecond._native import block_update_2x2

        native_direction = np.empty_like(gradient)
        block_update_2x2(packed, gradient, np.zeros_like(gradient), 1.0, native_direction)
        native_error = float(np.max(np.abs(native_direction - expected)))
        assert native_error < 1e-12

    assert numpy_error < 1e-12
    report = {
        "block_count": block_count,
        "numpy_max_abs_error_vs_linalg_solve": numpy_error,
        "native_max_abs_error_vs_linalg_solve": native_error,
        "native_kernel_available": kernel_available(),
        "gate": 1e-10,
    }
    write_json(ARTIFACTS / "kernel-report.json", report)
    REPORTS["kernel"] = report
    return report


def check_sparse_boundaries() -> dict:
    layout = contiguous_layout(64, node_count=4, block_size=2)
    rng = np.random.default_rng(81)
    dense = rng.normal(size=layout.n_params)
    shards = dense_to_sparse_shards(layout, dense)
    reduced = collect_sparse_shards(layout, shards, check_ownership=True)
    dense_error = float(np.max(np.abs(reduced - dense)))
    assert dense_error == 0.0

    # Explicit zero block at id 7; coordinates after it must remain aligned.
    explicit = bp.SparseBlockShard.from_pairs(
        "node-1",
        [
            (9, [1], [0.5]),
            (10, [0, 1], [1.25, -0.75]),
            (11, [0], [2.0]),
        ],
    )
    gradient = np.zeros(layout.n_params)
    from blockprecond.sparse import scatter_sparse_shard

    scatter_sparse_shard(layout, explicit, gradient, check_ownership=True)
    expected = np.zeros(layout.n_params)
    expected[19] = 0.5  # block 9 starts at 18, local index 1
    expected[20:22] = [1.25, -0.75]  # explicit zero block 10 starts at 20
    expected[22] = 2.0  # block 11 starts at 22
    boundary_error = float(np.max(np.abs(gradient - expected)))
    assert boundary_error == 0.0
    report = {
        "dense_sparse_roundtrip_max_abs_error": dense_error,
        "explicit_zero_block_boundary_max_abs_error": boundary_error,
        "shard_count": len(shards),
        "total_nonzero": int(sum(shard.nnz() for shard in shards)),
    }
    write_json(ARTIFACTS / "sparse-report.json", report)
    REPORTS["sparse"] = report
    return report


def check_trajectory_suite() -> dict:
    sweeps = []
    configurations = [
        (20261211, 2048, 600, 300),
        (7, 1024, 500, 250),
        (42, 512, 400, 200),
    ]
    worst_param_error = 0.0
    worst_direction_error = 0.0
    for seed, n_params, horizon, drift_step in configurations:
        problem = BlockQuadraticProblem(
            n_params=n_params,
            horizon=horizon,
            seed=seed,
            node_count=4,
            drift_step=drift_step,
        )
        oracle = run_high_precision_oracle(problem)
        central = run_package_trajectory(problem, sharded=False)
        sharded = run_package_trajectory(problem, sharded=True)
        central_error, central_step = trace_max_abs_error(
            central.parameters, oracle.parameters
        )
        shard_error, shard_step = trace_max_abs_error(
            sharded.parameters, oracle.parameters
        )
        direction_error = float(
            np.max(np.abs(sharded.directions.astype(np.longdouble) - oracle.directions))
        )
        alpha_error = float(np.max(np.abs(sharded.alphas - oracle.alphas)))
        worst_param_error = max(worst_param_error, central_error, shard_error)
        worst_direction_error = max(worst_direction_error, direction_error)

        assert central_error <= NUMERIC_GATE
        assert shard_error <= NUMERIC_GATE
        assert central_error < TIGHT_NUMERIC_GATE
        assert shard_error < TIGHT_NUMERIC_GATE
        assert direction_error < TIGHT_NUMERIC_GATE
        assert alpha_error == 0.0
        assert np.all(np.isfinite(sharded.losses))

        sweeps.append(
            {
                "seed": seed,
                "n_params": n_params,
                "horizon": horizon,
                "drift_step": drift_step,
                "central_vs_longdouble_max_abs": central_error,
                "central_worst_step": central_step,
                "sharded_vs_longdouble_max_abs": shard_error,
                "sharded_worst_step": shard_step,
                "direction_vs_longdouble_max_abs": direction_error,
                "alpha_max_abs_error": alpha_error,
                "final_loss": float(sharded.losses[-1]),
                "zero_block_ids": list(problem.zero_block_ids),
            }
        )

    report = {
        "gate_max_abs_error": NUMERIC_GATE,
        "tight_engineering_gate": TIGHT_NUMERIC_GATE,
        "worst_parameter_error": worst_param_error,
        "worst_direction_error": worst_direction_error,
        "sweeps": sweeps,
        "passed": worst_param_error <= NUMERIC_GATE
        and worst_direction_error <= NUMERIC_GATE,
    }
    write_json(ARTIFACTS / "numeric-report.json", report)
    write_json(ARTIFACTS / "trajectory-report.json", report)
    REPORTS["trajectory"] = report
    return report


def check_fault_recovery_and_order() -> dict:
    problem = BlockQuadraticProblem(
        n_params=1024, horizon=600, seed=321, node_count=4, drift_step=300
    )
    oracle = run_high_precision_oracle(problem)
    healthy = run_package_trajectory(problem, sharded=True)
    failed = run_package_trajectory(
        problem,
        sharded=True,
        fault_step=360,
        fault_node="node-1",
    )
    reordered = run_package_trajectory(
        problem,
        sharded=True,
        order=("node-3", "node-1", "node-0", "node-2"),
    )
    oracle_error, oracle_step = trace_max_abs_error(failed.parameters, oracle.parameters)

    assert len(failed.runtime.recovery_events) == 1
    event = failed.runtime.recovery_events[0]
    assert event.node_id == "node-1"
    assert event.step == 360
    assert failed.runtime.reset_count == 0
    assert failed.runtime.missing_nodes() == []
    assert healthy.runtime.all_checksum() == failed.runtime.all_checksum()
    assert np.array_equal(failed.parameters, healthy.parameters)
    assert np.array_equal(failed.directions, healthy.directions)
    assert np.array_equal(reordered.parameters, healthy.parameters)
    assert oracle_error <= NUMERIC_GATE

    recovery_trace_path = RECOVERY_DIR / "fault-trajectory.jsonl"
    with recovery_trace_path.open("w", encoding="utf-8") as handle:
        for step, (healthy_value, failed_value) in enumerate(
            zip(healthy.parameters, failed.parameters)
        ):
            handle.write(
                json.dumps(
                    {
                        "step": step,
                        "healthy_parameter_norm": float(np.linalg.norm(healthy_value)),
                        "failed_parameter_norm": float(np.linalg.norm(failed_value)),
                        "max_abs_difference": float(np.max(np.abs(healthy_value - failed_value))),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    report = {
        "fault_step": 360,
        "fault_node": "node-1",
        "recovery_events": [event.to_dict()],
        "reset_count": failed.runtime.reset_count,
        "checksum_after_recovery": failed.runtime.all_checksum(),
        "healthy_checksum": healthy.runtime.all_checksum(),
        "recovered_vs_healthy_parameter_max_abs": float(
            np.max(np.abs(failed.parameters - healthy.parameters))
        ),
        "reordered_vs_default_parameter_max_abs": float(
            np.max(np.abs(reordered.parameters - healthy.parameters))
        ),
        "failed_vs_longdouble_max_abs": oracle_error,
        "failed_oracle_worst_step": oracle_step,
        "trace_path": str(recovery_trace_path.relative_to(ROOT)),
    }
    write_json(ARTIFACTS / "recovery-report.json", report)
    REPORTS["recovery"] = report
    return report


def check_checkpoint_resume() -> dict:
    problem = BlockQuadraticProblem(
        n_params=1024, horizon=600, seed=77, node_count=4, drift_step=300
    )
    continuous = run_package_trajectory(problem, sharded=True)

    parameters = problem.theta0.copy()
    preconditioner = BlockPreconditioner(problem.layout, packed=problem.base_packed.copy())
    runtime = ShardRuntime(problem.layout, preconditioner)
    optimizer = bp.BlockPreconditionedOptimizer(
        parameters,
        problem.layout,
        preconditioner,
        schedule=problem.schedule,
        runtime=runtime,
    )
    for step in range(300):
        gradient = problem.gradient(optimizer.parameters, step)
        optimizer.step(gradient, step=step)

    checkpoint_dir = RECOVERY_DIR / "checkpoint"
    checkpoint_path = save_optimizer_checkpoint(
        checkpoint_dir,
        parameters=optimizer.parameters,
        packed=preconditioner.packed,
        layout=problem.layout,
        step=299,
        schedule={
            "learning_rate": problem.schedule.learning_rate,
            "minimum_learning_rate": problem.schedule.minimum_learning_rate,
            "warmup_steps": problem.schedule.warmup_steps,
            "horizon": problem.schedule.horizon,
            "decay": problem.schedule.decay,
        },
        extra={"seed": 77, "drift_step": 300},
    )
    loaded = load_optimizer_checkpoint(checkpoint_dir)
    resumed_parameters = loaded["parameters"].copy()
    resumed_matrix = BlockPreconditioner(problem.layout, packed=loaded["packed"])
    resumed_runtime = ShardRuntime(problem.layout, resumed_matrix)
    resumed_optimizer = bp.BlockPreconditionedOptimizer(
        resumed_parameters,
        problem.layout,
        resumed_matrix,
        schedule=problem.schedule,
        runtime=resumed_runtime,
    )

    for step in range(300, problem.horizon):
        if step == problem.drift_step:
            resumed_runtime.update_matrix(problem.drift_packed.copy(), step)
        gradient = problem.gradient(resumed_optimizer.parameters, step)
        resumed_optimizer.step(gradient, step=step)

    final_error = float(
        np.max(np.abs(resumed_optimizer.parameters - continuous.parameters[-1]))
    )
    assert final_error < 1e-12
    assert checkpoint_path.exists()
    assert (checkpoint_dir / "state.npz").exists()

    report = {
        "checkpoint_step": 299,
        "resume_from_step": 300,
        "horizon": problem.horizon,
        "final_parameter_max_abs_error_vs_continuous": final_error,
        "checkpoint_path": str(checkpoint_path.relative_to(ROOT)),
        "checkpoint_files": ["checkpoint.json", "state.npz"],
    }
    write_json(ARTIFACTS / "checkpoint-report.json", report)
    REPORTS["checkpoint"] = report
    return report


def check_no_silent_reset() -> dict:
    layout = contiguous_layout(64, node_count=2)
    runtime = ShardRuntime(layout, BlockPreconditioner(layout))
    runtime.fail_node("node-0")
    runtime.committed.clear()
    try:
        runtime.recover_node("node-0", step=1)
    except ShardRecoveryError as exc:
        error = str(exc)
    else:
        raise AssertionError("missing journal must not allow matrix reset")
    assert "refusing to reset" in error
    return {"expected_error": error, "reset_count": runtime.reset_count}


def check_stale_inverse_guard() -> dict:
    layout = contiguous_layout(16, node_count=1)
    matrix = BlockPreconditioner(layout)
    assert not hasattr(matrix, "inverse")
    assert not hasattr(matrix, "_inverse_cache")
    checksum_before = matrix.checksum
    gradient = np.random.default_rng(12).normal(size=16)
    direction_before = np.empty(16)
    matrix.apply_update(np.zeros(16), gradient, 1.0, direction_before, use_native=False)

    replacement = matrix.packed.copy() * 1.5
    matrix.replace_packed(replacement)
    direction_after = np.empty(16)
    matrix.apply_update(np.zeros(16), gradient, 1.0, direction_after, use_native=False)

    assert matrix.version == 2
    assert matrix.checksum != checksum_before
    assert not np.allclose(direction_before, direction_after)
    return {
        "version_before": 1,
        "version_after": matrix.version,
        "checksum_before": checksum_before,
        "checksum_after": matrix.checksum,
        "checksum_changed": matrix.checksum != checksum_before,
        "direction_max_change": float(np.max(np.abs(direction_before - direction_after))),
        "cached_inverse_present": False,
    }


def check_performance_gate() -> dict:
    report = benchmark_step(
        n_params=1_048_576,
        node_count=4,
        rounds=21,
        warmup=5,
        seed=123,
    )
    write_json(ARTIFACTS / "benchmark-report.json", report)
    REPORTS["benchmark"] = report
    assert report["native_kernel"]
    assert report["state_ratio_to_parameters"] <= STATE_RATIO_LIMIT + 1e-12
    assert report["overhead_ratio_preconditioned_over_clip"] <= PERFORMANCE_RATIO_LIMIT
    return report


def main() -> int:
    started = datetime.now(timezone.utc).isoformat()
    record("layout_contract", "contract", check_layout_contract)
    record("state_budget_1_5x_parameters", "resource", check_state_budget)
    record("block_kernel_parity", "numeric", check_kernel_parity)
    record("sparse_shard_boundaries", "shard", check_sparse_boundaries)
    record("long_trajectory_400_to_600_steps", "numeric", check_trajectory_suite)
    record("node_loss_recovery_and_order", "recovery", check_fault_recovery_and_order)
    record("checkpoint_resume_parity", "recovery", check_checkpoint_resume)
    record("missing_journal_refuses_reset", "recovery", check_no_silent_reset)
    record("current_matrix_no_stale_inverse", "stability", check_stale_inverse_guard)
    record("performance_1_3x_clip_budget", "performance", check_performance_gate)

    passed = all(check["passed"] for check in CHECKS)
    report = {
        "project": "blockprecond",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "started_at_utc": started,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "native_kernel_available": kernel_available(),
        "numeric_gate": NUMERIC_GATE,
        "performance_ratio_limit": PERFORMANCE_RATIO_LIMIT,
        "state_ratio_limit": STATE_RATIO_LIMIT,
        "passed": passed,
        "check_count": len(CHECKS),
        "passed_check_count": sum(check["passed"] for check in CHECKS),
        "checks": CHECKS,
        "reports": {
            name: {
                path.name: str(path.relative_to(ROOT))
                for path in (
                    ARTIFACTS / "numeric-report.json",
                    ARTIFACTS / "trajectory-report.json",
                    ARTIFACTS / "recovery-report.json",
                    ARTIFACTS / "checkpoint-report.json",
                    ARTIFACTS / "state-report.json",
                    ARTIFACTS / "benchmark-report.json",
                )
                if path.exists()
            }
            for name in ["files"]
        },
    }
    write_json(ARTIFACTS / "acceptance-report.json", report)
    summary = {
        "passed": passed,
        "passed_check_count": report["passed_check_count"],
        "check_count": report["check_count"],
        "acceptance_report": str((ARTIFACTS / "acceptance-report.json").relative_to(ROOT)),
    }
    print("\nACCEPTANCE_SUMMARY " + json.dumps(summary, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
