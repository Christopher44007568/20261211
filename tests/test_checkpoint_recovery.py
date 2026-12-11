import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from dcgn import (
    CheckpointStore,
    DistributedGroupNorm,
    GroupPlan,
    build_nodes,
    spatial_partition,
    whole_machine_reference,
    compare_batch_result,
)

try:  # Support both discovery layouts.
    from .support import make_activation
except ImportError:  # pragma: no cover - discovery layout fallback
    from support import make_activation


class CheckpointRecoveryTests(unittest.TestCase):
    def test_journal_reuse_and_recovered_affine_in_new_coordinator(self):
        n, c, s = 3, 7, 16
        x, dout, affine = make_activation(201, n, c, s)
        plan = GroupPlan.from_num_groups(c, 3)
        shards = spatial_partition(["node-a", "node-b", "node-c"], n, s, [5, 5, 6])

        with tempfile.TemporaryDirectory() as tmp:
            store = CheckpointStore(Path(tmp) / "ckpt")
            coordinator = DistributedGroupNorm(plan, affine, kernel="native", store=store, parallel=False)
            nodes = build_nodes(shards, x, plan, s, dout)
            first = coordinator.run_batch("resume-batch", nodes, n, s)
            self.assertEqual(first.coverage_checks["computed_nodes"], ["node-a", "node-b", "node-c"])

            coordinator.apply_sgd(first, learning_rate=0.01)
            topology_hash = first.topology_fingerprint
            coordinator.persist_state("resume-batch", topology_hash, first)

            recovered = DistributedGroupNorm.from_store(store, kernel="native", parallel=False)
            for index in range(c):
                self.assertAlmostEqual(recovered.affine.gamma[index], coordinator.affine.gamma[index], places=14)
                self.assertAlmostEqual(recovered.affine.beta[index], coordinator.affine.beta[index], places=14)

            resumed_nodes = build_nodes(shards, x, plan, s, dout)
            resumed = recovered.run_batch("resume-batch", resumed_nodes, n, s)
            self.assertEqual(
                sorted(resumed.coverage_checks["reused_journal_nodes"]),
                ["node-a", "node-b", "node-c"],
            )
            reference = whole_machine_reference(
                x, plan, n, s, recovered.affine, dout
            )
            self.assertEqual(compare_batch_result(resumed, reference, 1e-10), [])

    def test_new_process_crash_and_resume_demo(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp) / "recovery"
            first = subprocess.run(
                [sys.executable, "-m", "dcgn.recovery_demo", "--workdir", str(workdir), "--stage", "first"],
                cwd=root,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(first.returncode, 42, msg=first.stderr + first.stdout)
            self.assertTrue((workdir / "checkpoint" / "checkpoint.json").is_file())

            resume = subprocess.run(
                [sys.executable, "-m", "dcgn.recovery_demo", "--workdir", str(workdir), "--stage", "resume"],
                cwd=root,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(resume.returncode, 0, msg=resume.stderr + resume.stdout)
            report = json.loads((workdir / "recovery-result.json").read_text(encoding="utf-8"))
            self.assertTrue(report["passed"], msg=report)
            self.assertLess(report["max_output_relative_error"], 1e-7)
            self.assertLess(report["max_gamma_grad_relative_error"], 1e-7)
            self.assertLess(report["max_beta_grad_relative_error"], 1e-7)
            self.assertEqual(len(report["reused_journal_nodes"]), 3)

    def test_membership_change_uses_separate_topology_journal(self):
        n, c, s = 2, 8, 24
        x, dout, affine = make_activation(202, n, c, s)
        plan = GroupPlan.from_num_groups(c, 4)

        with tempfile.TemporaryDirectory() as tmp:
            store = CheckpointStore(Path(tmp) / "ckpt")
            coordinator = DistributedGroupNorm(plan, affine, kernel="native", store=store, parallel=False)

            two_nodes = build_nodes(spatial_partition(["old-0", "old-1"], n, s), x, plan, s, dout)
            first = coordinator.run_batch("membership-batch", two_nodes, n, s)
            self.assertEqual(first.coverage_checks["reused_journal_nodes"], [])

            four_shards = spatial_partition(["new-0", "new-1", "new-2", "new-3"], n, s)
            four_nodes = build_nodes(four_shards, x, plan, s, dout)
            second = coordinator.run_batch("membership-batch", four_nodes, n, s)
            self.assertEqual(second.coverage_checks["reused_journal_nodes"], [])
            self.assertEqual(
                second.coverage_checks["computed_nodes"],
                ["new-0", "new-1", "new-2", "new-3"],
            )
            reference = whole_machine_reference(x, plan, n, s, affine, dout)
            self.assertEqual(compare_batch_result(second, reference, 1e-10), [])
            self.assertNotEqual(first.topology_fingerprint, second.topology_fingerprint)


if __name__ == "__main__":
    unittest.main()
