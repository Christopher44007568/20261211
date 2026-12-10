#!/usr/bin/env python3
"""Small end-to-end demonstration of blockprecond."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = Path("/home/hj/.local/lib/python3.12/site-packages")
for path in (str(SITE), str(ROOT)):
    if Path(path).is_dir() and path not in sys.path:
        sys.path.insert(0, path)

import numpy as np

import blockprecond as bp


def main() -> int:
    problem = bp.BlockQuadraticProblem(
        n_params=512,
        horizon=300,
        seed=20261211,
        node_count=4,
        drift_step=150,
    )

    oracle = bp.run_high_precision_oracle(problem)
    sharded = bp.run_package_trajectory(problem, sharded=True)
    failed = bp.run_package_trajectory(
        problem,
        sharded=True,
        fault_step=120,
        fault_node="node-1",
    )

    error, step = bp.trace_max_abs_error(sharded.parameters, oracle.parameters)
    recovery_error = float(np.max(np.abs(failed.parameters - sharded.parameters)))

    print(f"native kernel: {bp._native.kernel_available()}")
    print(f"state ratio: {sharded.optimizer.preconditioner.state_ratio:.3f} (limit 1.5)")
    print(f"300-step sharded vs long-double max error: {error:.3e} at step {step}")
    print(f"node-loss recovery trajectory max difference: {recovery_error:.3e}")
    print(f"recovery events: {[event.to_dict() for event in failed.runtime.recovery_events]}")
    print("Run `./run_acceptance.sh` for the full numeric, recovery, state, and performance gates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
