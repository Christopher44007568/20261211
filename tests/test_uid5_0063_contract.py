"""UID 5-0063 acceptance contract.

These tests exercise the exact failure modes in the task statement:
arbitrary arrival order, members leaving and rejoining, exact duplicate
submissions, old/placeholder snapshots, late verified members, fresh-process
recovery and deterministic restart output.
"""

from __future__ import annotations

import array
import json
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from snapmerge import (
    TensorRole,
    TensorSpec,
    SnapshotSynchronizer,
    max_abs_diff,
    recover,
    wait_for_members,
    write_snapshot,
)
from snapmerge.cli import load_merged_tensors
from tests.refutil import make_tensors, new_rng, reference_weighted_mean

REPO_ROOT = Path(__file__).resolve().parents[1]
SPECS = [
    TensorSpec("model", TensorRole.PARAMETER),
    TensorSpec("momentum", TensorRole.MOMENTUM),
    TensorSpec("smooth", TensorRole.EMA),
]
NAMES = [spec.name for spec in SPECS]
TOLERANCE = 1e-10


def build_contract_world(root: Path):
    """Create winners, out-of-order versions, copies and poisoned snapshots."""

    rng = new_rng(50063)
    snapshot_root = root / "snapshots"
    duplicate_root = root / "duplicates"
    snapshot_root.mkdir(parents=True)
    duplicate_root.mkdir(parents=True)

    members = ["alpha", "beta", "gamma", "delta", "epsilon"]
    versions = {
        "alpha": [1, 2],
        "beta": [1],
        "gamma": [1, 2, 3],
        "delta": [1, 2],
        "epsilon": [1],
    }
    records = []
    submissions = []

    for member_index, member in enumerate(members):
        for version in versions[member]:
            sample_count = 17 * (member_index + 1) + 7 * version + rng.randint(0, 19)
            tensors = make_tensors(rng, NAMES, length=128, scale=8.0)
            path = snapshot_root / f"{member}-v{version}"
            write_snapshot(
                path,
                member_id=member,
                version=version,
                sample_count=sample_count,
                tensors=tensors,
                specs=SPECS,
            )
            record = {
                "member_id": member,
                "version": version,
                "sample_count": sample_count,
                "tensors": tensors,
            }
            records.append(record)
            submissions.append({"path": path, "kind": "original"})

            # A reconnecting member can resubmit the same verified version from
            # another directory.  The ledger must collapse both copies.
            if (member_index + version) % 2 == 0:
                duplicate_path = duplicate_root / f"{member}-v{version}-copy"
                shutil.copytree(path, duplicate_path)
                submissions.append({"path": duplicate_path, "kind": "duplicate"})

    placeholder = snapshot_root / "ghost-placeholder"
    placeholder.mkdir()
    (placeholder / "manifest.json").write_text(
        json.dumps(
            {
                "format": "snapmerge/1",
                "member_id": "ghost",
                "version": 1,
                "sample_count": 1,
                "tensors": {},
            }
        ),
        encoding="utf-8",
    )

    stale_path = snapshot_root / "retired-v0"
    write_snapshot(
        stale_path,
        member_id="retired",
        version=0,
        sample_count=999,
        tensors={name: array.array("d", [1_000_000.0] * 128) for name in NAMES},
        specs=SPECS,
    )

    tampered_path = snapshot_root / "bad-checksum"
    write_snapshot(
        tampered_path,
        member_id="badcheck",
        version=1,
        sample_count=999,
        tensors={name: array.array("d", [1_000_000.0] * 128) for name in NAMES},
        specs=SPECS,
    )
    tensor_file = next((tampered_path / "tensors").iterdir())
    raw = bytearray(tensor_file.read_bytes())
    raw[-1] ^= 0xFF
    tensor_file.write_bytes(bytes(raw))

    submissions.extend(
        [
            {"path": placeholder, "kind": "placeholder"},
            {"path": stale_path, "kind": "stale"},
            {"path": tampered_path, "kind": "tampered"},
        ]
    )
    return records, submissions


class Uid50063ContractTest(unittest.TestCase):
    def test_many_arrival_orders_match_reference(self):
        with tempfile.TemporaryDirectory(prefix="uid5-0063-order-") as tmp:
            root = Path(tmp)
            records, submissions = build_contract_world(root)
            expected, expected_total, expected_winners = reference_weighted_mean(records)

            orders = []
            first = submissions[:]
            random.Random(6301).shuffle(first)
            orders.append(first)
            for seed in range(16):
                order = submissions[:]
                random.Random(6300 + seed).shuffle(order)
                orders.append(order)

            for order_index, order in enumerate(orders):
                with self.subTest(order=order_index):
                    synchronizer = SnapshotSynchronizer(SPECS, min_version=1)
                    for submission in order:
                        synchronizer.ingest_directory(submission["path"])

                    result = synchronizer.merge()
                    self.assertEqual(result.member_count, len(expected_winners))
                    self.assertEqual(result.total_sample_count, expected_total)
                    self.assertEqual(
                        sorted(item.member_id for item in result.included),
                        sorted(item["member_id"] for item in expected_winners),
                    )
                    for name in NAMES:
                        error = max_abs_diff(result.tensors[name], expected[name])
                        self.assertLess(error, TOLERANCE)

                    reasons = {item.reason.value for item in synchronizer.rejected}
                    self.assertIn("duplicate", reasons)
                    self.assertIn("stale_version", reasons)
                    self.assertIn("placeholder", reasons)
                    self.assertIn("tensor_mismatch", reasons)

    def test_disk_restart_is_deterministic_and_within_budget(self):
        with tempfile.TemporaryDirectory(prefix="uid5-0063-restart-") as tmp:
            root = Path(tmp)
            records, _ = build_contract_world(root)
            expected, expected_total, _ = reference_weighted_mean(records)
            inputs = [root / "snapshots", root / "duplicates"]

            first_output = root / "recovered-1"
            second_output = root / "recovered-2"
            first_result, first_report = recover(
                first_output,
                inputs,
                specs=SPECS,
                min_version=1,
                deadline_seconds=10.0,
            )
            second_result, second_report = recover(
                second_output,
                inputs,
                specs=SPECS,
                min_version=1,
                deadline_seconds=10.0,
            )

            self.assertEqual(first_result.total_sample_count, expected_total)
            self.assertEqual(second_result.total_sample_count, expected_total)
            self.assertLess(first_report.elapsed_seconds, 10.0)
            self.assertLess(second_report.elapsed_seconds, 10.0)
            self.assertEqual(first_report.member_count, 5)
            self.assertEqual(second_report.member_count, 5)

            for output in (first_output, second_output):
                merged = load_merged_tensors(output)
                for name in NAMES:
                    self.assertLess(
                        max_abs_diff(merged[name], expected[name]), TOLERANCE
                    )

            for name in NAMES:
                self.assertEqual(
                    (first_output / "tensors" / f"{name}.npy").read_bytes(),
                    (second_output / "tensors" / f"{name}.npy").read_bytes(),
                )
            self.assertEqual(
                (first_output / "manifest.json").read_bytes(),
                (second_output / "manifest.json").read_bytes(),
            )

    def test_cli_fresh_process_recovery(self):
        with tempfile.TemporaryDirectory(prefix="uid5-0063-cli-") as tmp:
            root = Path(tmp)
            records, _ = build_contract_world(root)
            expected, _, _ = reference_weighted_mean(records)
            output = root / "cli-recovered"

            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "snapmerge",
                    "merge",
                    str(output),
                    str(root / "snapshots"),
                    str(root / "duplicates"),
                    "--min-version",
                    "1",
                    "--deadline",
                    "10",
                ],
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(process.stdout)
            self.assertEqual(report["member_count"], 5)
            self.assertLess(report["elapsed_seconds"], 10.0)

            merged = load_merged_tensors(output)
            for name in NAMES:
                self.assertLess(max_abs_diff(merged[name], expected[name]), TOLERANCE)

    def test_wait_for_late_rejoining_member(self):
        with tempfile.TemporaryDirectory(prefix="uid5-0063-late-") as tmp:
            incoming = Path(tmp) / "incoming"
            incoming.mkdir()
            write_snapshot(
                incoming / "alpha-v1",
                member_id="alpha",
                version=1,
                sample_count=4,
                tensors={name: array.array("d", [1.0] * 16) for name in NAMES},
                specs=SPECS,
            )

            def publish_late_member():
                write_snapshot(
                    incoming / "beta-v2",
                    member_id="beta",
                    version=2,
                    sample_count=12,
                    tensors={name: array.array("d", [3.0] * 16) for name in NAMES},
                    specs=SPECS,
                )

            timer = threading.Timer(0.15, publish_late_member)
            timer.start()
            wait_started = time.perf_counter()
            try:
                synchronizer = wait_for_members(
                    [incoming],
                    ["alpha", "beta"],
                    specs=SPECS,
                    min_version=1,
                    timeout_seconds=5.0,
                    poll_interval_seconds=0.02,
                )
            finally:
                timer.join()
            wait_elapsed = time.perf_counter() - wait_started
            self.assertGreaterEqual(wait_elapsed, 0.1)

            self.assertEqual(
                set(synchronizer.winning_members), {"alpha", "beta"}
            )
            output = Path(tmp) / "after-late"
            result, report = recover(
                output,
                [incoming],
                specs=SPECS,
                min_version=1,
                deadline_seconds=10.0,
                wait_for_members_ids=["alpha", "beta"],
                wait_timeout_seconds=5.0,
                poll_interval_seconds=0.02,
            )
            self.assertEqual(result.total_sample_count, 16)
            merged = load_merged_tensors(output)
            expected_value = (4.0 * 1.0 + 12.0 * 3.0) / 16.0
            for name in NAMES:
                self.assertAlmostEqual(merged[name][0], expected_value, places=12)
            self.assertGreaterEqual(report.wait_seconds, 0.0)

    def test_wait_timeout_reports_missing_member(self):
        with tempfile.TemporaryDirectory(prefix="uid5-0063-wait-timeout-") as tmp:
            incoming = Path(tmp) / "incoming"
            incoming.mkdir()
            with self.assertRaises(TimeoutError):
                wait_for_members(
                    [incoming],
                    ["never-arrives"],
                    specs=SPECS,
                    timeout_seconds=0.05,
                    poll_interval_seconds=0.01,
                )


if __name__ == "__main__":
    unittest.main()
