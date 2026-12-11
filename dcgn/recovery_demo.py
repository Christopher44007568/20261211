"""Command-line breakpoint/recovery demonstration used by acceptance tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from array import array
from pathlib import Path
from typing import Any

from .checkpoint import CheckpointStore
from .distributed import DistributedGroupNorm, build_nodes, topology_fingerprint
from .model import AffineParameters, GroupPlan, spatial_partition
from .reference import compare_batch_result, whole_machine_reference


CONFIG = {
    "sample_count": 5,
    "channels": 8,
    "spatial_count": 32,
    "group_count": 3,  # balanced sizes are 3, 3, 2: the last group is short
    "node_count": 3,
    "batch_id": "recovery-batch-0001",
    "seed": 50070,
}


def make_fixture(seed: int = CONFIG["seed"]):
    rng = random.Random(seed)
    n = CONFIG["sample_count"]
    c = CONFIG["channels"]
    s = CONFIG["spatial_count"]
    length = n * c * s
    x = array("d", (rng.gauss(0.0, 1.0) for _ in range(length)))
    dout = array("d", (rng.gauss(0.0, 1.0) for _ in range(length)))
    gamma = array("d", [1.0 + 0.08 * rng.random() for _ in range(c)])
    beta = array("d", [0.04 * rng.random() for _ in range(c)])
    affine = AffineParameters(gamma, beta)
    plan = GroupPlan.from_num_groups(c, CONFIG["group_count"], eps=1e-5)
    node_ids = [f"recovery-node-{index}" for index in range(CONFIG["node_count"])]
    shards = spatial_partition(node_ids, n, s)
    return plan, affine, shards, x, dout


def digest_array(values: array[float]) -> str:
    return hashlib.sha256(values.tobytes()).hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def stage_first(workdir: Path) -> int:
    workdir.mkdir(parents=True, exist_ok=True)
    store = CheckpointStore(workdir / "checkpoint")
    plan, affine, shards, x, dout = make_fixture()

    # Durable affine/plan state exists before the simulated crash.
    store.write_affine(affine)
    store.write_checkpoint(
        {
            "step": 0,
            "last_batch_id": None,
            "plan": plan.to_dict(),
            "last_topology_fingerprint": None,
            "last_family_stats": [],
        }
    )

    nodes = build_nodes(shards, x, plan, CONFIG["spatial_count"], dout)
    coordinator = DistributedGroupNorm(plan, affine, kernel="native", store=store, parallel=False)
    for node in nodes:
        node.bind_plan(plan)

    topology_hash = topology_fingerprint(shards)
    plan_hash = plan.fingerprint()
    coordinator._run_nodes(  # noqa: SLF001 - demo intentionally exercises phase-one journal
        lambda node: coordinator._collect_statistics(
            node, CONFIG["batch_id"], topology_hash, plan_hash
        ),
        nodes,
    )

    write_json(
        workdir / "stage.json",
        {
            "stage": "first",
            "batch_id": CONFIG["batch_id"],
            "topology_fingerprint": topology_hash,
            "plan_fingerprint": plan_hash,
            "journal_nodes": store.list_contribution_node_ids(
                CONFIG["batch_id"], topology_hash
            ),
        },
    )
    print(json.dumps({"stage": "first", "crashed_after_journal": True}, ensure_ascii=False))
    return 42


def stage_resume(workdir: Path) -> int:
    store = CheckpointStore(workdir / "checkpoint")
    plan, affine, shards, x, dout = make_fixture()
    coordinator = DistributedGroupNorm.from_store(store, kernel="native", parallel=False)

    # The recovered affine must equal the pre-crash deterministic parameters.
    if len(coordinator.affine.gamma) != plan.channels:
        raise RuntimeError("recovered affine length mismatch")

    nodes = build_nodes(shards, x, plan, CONFIG["spatial_count"], dout)
    result = coordinator.run_batch(
        CONFIG["batch_id"],
        nodes,
        CONFIG["sample_count"],
        CONFIG["spatial_count"],
        assemble_output=True,
        persist=True,
    )
    reference = whole_machine_reference(x, plan, CONFIG["sample_count"], CONFIG["spatial_count"], affine, dout)
    mismatches = compare_batch_result(result, reference, tolerance=1e-10)

    output_error = 0.0
    if result.output is not None:
        output_error = max(
            abs(actual - expected) / max(abs(expected), 1e-12)
            for actual, expected in zip(result.output, reference.output, strict=True)
        )
    gamma_error = max(
        abs(actual - expected) / max(abs(expected), 1e-12)
        for actual, expected in zip(result.gamma_grad, reference.gamma_grad, strict=True)
    )
    beta_error = max(
        abs(actual - expected) / max(abs(expected), 1e-12)
        for actual, expected in zip(result.beta_grad, reference.beta_grad, strict=True)
    )

    payload = {
        "stage": "resume",
        "passed": not mismatches and output_error < 1e-7 and gamma_error < 1e-7 and beta_error < 1e-7,
        "mismatches": mismatches,
        "max_output_relative_error": output_error,
        "max_gamma_grad_relative_error": gamma_error,
        "max_beta_grad_relative_error": beta_error,
        "reused_journal_nodes": result.coverage_checks["reused_journal_nodes"],
        "computed_nodes": result.coverage_checks["computed_nodes"],
        "output_sha256": digest_array(result.output) if result.output is not None else None,
        "gamma_grad_sha256": digest_array(result.gamma_grad),
        "beta_grad_sha256": digest_array(result.beta_grad),
        "group_order": list(result.group_identity_order),
        "empty_group_ids": list(result.empty_group_ids),
    }
    write_json(workdir / "recovery-result.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if payload["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--stage", choices=["first", "resume"], required=True)
    args = parser.parse_args(argv)
    if args.stage == "first":
        return stage_first(args.workdir)
    return stage_resume(args.workdir)


if __name__ == "__main__":
    sys.exit(main())
