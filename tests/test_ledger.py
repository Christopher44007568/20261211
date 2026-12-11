from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from parameter_version_ledger import (  # noqa: E402
    GENESIS_HASH,
    PROCESSING_BUDGET_RATIO,
    STATE_BUDGET_RATIO,
    FullPrecisionReplica,
    LowPrecisionWorker,
    MixedPrecisionCoordinator,
    Proposal,
    RejectReason,
    Update,
    maximum_absolute_error,
)


def sparse_update(step: int, dimensions: int) -> Update:
    index = step % dimensions
    return Update(f"operation-{step}", {index: 0.01 * ((step % 7) + 1)})


class VersionLedgerTest(unittest.TestCase):
    def test_six_hundred_step_chain_stays_exactly_on_full_precision_reference(self) -> None:
        dimensions = 256
        coordinator = MixedPrecisionCoordinator(dimensions, ["worker-a"], scale=0.01)
        worker = coordinator.make_worker("worker-a")
        reference = FullPrecisionReplica(dimensions)

        for step in range(600):
            update = sparse_update(step, dimensions)
            result = coordinator.commit(worker.plan(f"commit-{step}", update))
            self.assertTrue(result.accepted)
            reference.apply(update)

        self.assertEqual(coordinator.ledger.version, 600)
        self.assertEqual(coordinator.master_state_hash, reference.state_hash)
        self.assertLess(maximum_absolute_error(coordinator.master_values, reference.values), 1e-6)
        self.assertTrue(coordinator.ledger.audit_chain_is_valid())

    def test_long_chain_matches_full_precision_reference_after_reconnect_and_rollback(self) -> None:
        dimensions = 128
        coordinator = MixedPrecisionCoordinator(dimensions, ["worker-a", "worker-b"], scale=0.01)
        worker = coordinator.make_worker("worker-a")
        reference = FullPrecisionReplica(dimensions)
        history: list[Update] = []

        for step in range(320):
            if step == 100:
                continue
            update = sparse_update(step, dimensions)
            result = coordinator.commit(worker.plan(f"commit-{step}-{worker.worker_id}", update))
            self.assertTrue(result.accepted, result.reason)
            reference.apply(update)
            history.append(update)
            if step == 99:
                disconnected_worker = coordinator.make_worker("worker-b")
                stale_proposal = disconnected_worker.plan(
                    "stale-commit",
                    Update("stale-operation", {0: 0.03}),
                )
                next_update = sparse_update(100, dimensions)
                next_result = coordinator.commit(worker.plan("commit-100-worker-a", next_update))
                self.assertTrue(next_result.accepted)
                reference.apply(next_update)
                history.append(next_update)
                stale_result = coordinator.commit(stale_proposal)
                self.assertFalse(stale_result.accepted)
                self.assertEqual(stale_result.reason, RejectReason.STALE_BASE)
                coordinator.sync_worker(disconnected_worker)
                worker = disconnected_worker

        self.assertEqual(coordinator.ledger.version, 320)
        self.assertEqual(coordinator.master_state_hash, reference.state_hash)
        self.assertLess(maximum_absolute_error(coordinator.master_values, reference.values), 1e-6)

        rollback_to = 137
        coordinator.rollback(rollback_to, history)
        rolled_reference = FullPrecisionReplica(dimensions)
        for update in history[:rollback_to]:
            rolled_reference.apply(update)

        self.assertEqual(coordinator.ledger.version, rollback_to)
        self.assertEqual(coordinator.ledger.epoch, 1)
        self.assertEqual(coordinator.master_state_hash, rolled_reference.state_hash)
        self.assertLess(maximum_absolute_error(coordinator.master_values, rolled_reference.values), 1e-6)

        stale_after_rollback = worker.plan(
            "after-rollback-stale",
            Update("after-rollback-operation", {1: 0.02}),
        )
        stale_result = coordinator.commit(stale_after_rollback)
        self.assertFalse(stale_result.accepted)
        self.assertEqual(stale_result.reason, RejectReason.STALE_BASE)
        self.assertEqual(coordinator.master_state_hash, double_hash(rolled_reference.values))

        old_commit = worker.plan("commit-200-worker-b", Update("operation-200", {3: 0.04}))
        old_commit_result = coordinator.commit(old_commit)
        self.assertFalse(old_commit_result.accepted)
        self.assertEqual(old_commit_result.reason, RejectReason.STALE_BASE)
        self.assertEqual(coordinator.master_state_hash, double_hash(rolled_reference.values))

        coordinator.sync_worker(worker)
        post_rollback = Update("post-rollback", {2: 0.05})
        accepted = coordinator.commit(worker.plan("post-rollback-commit", post_rollback))
        self.assertTrue(accepted.accepted)

        rolled_reference.apply(post_rollback)
        self.assertLess(maximum_absolute_error(coordinator.master_values, rolled_reference.values), 1e-6)
        self.assertEqual(coordinator.ledger.accepted_chain()[-1].version, rollback_to + 1)
        self.assertTrue(coordinator.ledger.audit_chain_is_valid())

    def test_duplicate_proposal_is_rejected_without_changing_master(self) -> None:
        coordinator = MixedPrecisionCoordinator(8, ["worker-a"], scale=0.01)
        worker = coordinator.make_worker("worker-a")
        update = Update("operation-1", {0: 0.02})
        proposal = worker.plan("commit-1", update)

        first = coordinator.commit(proposal)
        master_after_first = coordinator.master_state_hash
        second = coordinator.commit(proposal)

        self.assertTrue(first.accepted)
        self.assertFalse(second.accepted)
        self.assertEqual(second.reason, RejectReason.DUPLICATE_COMMIT)
        self.assertEqual(coordinator.master_state_hash, master_after_first)
        self.assertEqual(coordinator.ledger.version, 1)
        self.assertEqual(coordinator.ledger.entries[-1].kind, "rejected")

    def test_reused_operation_requires_new_commit_and_keeps_master(self) -> None:
        coordinator = MixedPrecisionCoordinator(8, ["worker-a"], scale=0.01)
        worker = coordinator.make_worker("worker-a")
        update = Update("operation-1", {0: 0.02})
        first = coordinator.commit(worker.plan("commit-1", update))
        coordinator.sync_worker(worker)

        master_hash = coordinator.master_state_hash
        second = coordinator.commit(worker.plan("commit-2", update))

        self.assertTrue(first.accepted)
        self.assertFalse(second.accepted)
        self.assertEqual(second.reason, RejectReason.REUSED_OPERATION)
        self.assertEqual(coordinator.master_state_hash, master_hash)

    def test_multiple_rollbacks_keep_one_connected_update_chain(self) -> None:
        coordinator = MixedPrecisionCoordinator(8, ["worker-a"], scale=0.01)
        worker = coordinator.make_worker("worker-a")
        history = []
        reference = FullPrecisionReplica(8)

        for step in range(12):
            update = Update(f"operation-{step}", {step % 8: 0.01})
            result = coordinator.commit(worker.plan(f"commit-{step}", update))
            self.assertTrue(result.accepted)
            history.append(update)
            reference.apply(update)

        coordinator.rollback(5, history)
        coordinator.sync_worker(worker)
        first_branch = Update("branch-1", {0: 0.02})
        result = coordinator.commit(worker.plan("branch-commit-1", first_branch))
        self.assertTrue(result.accepted)
        history.append(first_branch)

        coordinator.rollback(3, history)
        coordinator.sync_worker(worker)
        second_branch = Update("branch-2", {1: 0.03})
        result = coordinator.commit(worker.plan("branch-commit-2", second_branch))
        self.assertTrue(result.accepted)

        chain = coordinator.ledger.accepted_chain()
        self.assertEqual([entry.version for entry in chain], [1, 2, 3, 4])
        self.assertEqual(chain[-1].operation_id, "branch-2")

        expected = FullPrecisionReplica(8)
        for update in history[:3]:
            expected.apply(update)
        expected.apply(second_branch)
        self.assertEqual(coordinator.master_state_hash, expected.state_hash)
        self.assertEqual(coordinator.ledger.epoch, 2)
        self.assertTrue(coordinator.ledger.audit_chain_is_valid())

    def test_ledger_records_one_causal_chain_for_both_replicas(self) -> None:
        coordinator = MixedPrecisionCoordinator(8, ["worker-a"], scale=0.01)
        worker = coordinator.make_worker("worker-a")
        result = coordinator.commit(worker.plan("commit-1", Update("operation-1", {0: 0.02})))
        entry = result.entry

        self.assertEqual(entry.previous_head_hash, GENESIS_HASH)
        self.assertEqual(entry.head_hash, coordinator.ledger.head_hash)
        self.assertEqual(entry.master_state_hash, coordinator.master_state_hash)
        self.assertEqual(entry.low_precision_state_hash, coordinator.low_precision_state_hash)
        self.assertEqual(entry.low_precision_state_hash, worker.state_hash)
        self.assertEqual(worker.values[0], 2)
        self.assertEqual([item.version for item in coordinator.ledger.accepted_chain()], [1])
        self.assertTrue(coordinator.ledger.audit_chain_is_valid())

        stale = worker.plan("stale-commit", Update("operation-2", {0: 0.01}))
        coordinator.commit(worker.plan("commit-2", Update("operation-2", {0: 0.01})))
        rejected = coordinator.commit(stale)
        self.assertFalse(rejected.accepted)
        self.assertTrue(coordinator.ledger.audit_chain_is_valid())

    def test_mismatched_low_precision_payload_is_rejected_and_master_is_retained(self) -> None:
        coordinator = MixedPrecisionCoordinator(8, ["worker-a"], scale=0.01)
        worker = coordinator.make_worker("worker-a")
        update = Update("operation-1", {0: 0.02})
        proposal = worker.plan("commit-1", update)
        tampered = Proposal(
            worker_id=proposal.worker_id,
            commit_id="tampered-commit",
            update=update,
            base_version=proposal.base_version,
            base_epoch=proposal.base_epoch,
            base_head_hash=proposal.base_head_hash,
            low_precision_after=bytes([7]) + proposal.low_precision_after[1:],
        )

        result = coordinator.commit(tampered)

        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, RejectReason.STALE_BASE)
        self.assertEqual(coordinator.master_state_hash, FullPrecisionReplica(8).state_hash)
        self.assertEqual(coordinator.low_precision_state_hash, worker.state_hash)
        self.assertEqual(coordinator.ledger.version, 0)

    def test_unknown_worker_proposal_is_rejected_and_master_is_retained(self) -> None:
        coordinator = MixedPrecisionCoordinator(8, ["worker-a"], scale=0.01)
        coordinator.make_worker("worker-a")
        intruder = LowPrecisionWorker("intruder", 8, 0.01)
        proposal = intruder.plan("intruder-commit", Update("intruder-operation", {0: 0.01}))

        result = coordinator.commit(proposal)

        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, RejectReason.UNKNOWN_WORKER)
        self.assertEqual(coordinator.ledger.version, 0)
        self.assertEqual(coordinator.master_state_hash, FullPrecisionReplica(8).state_hash)

    def test_replica_budgets_are_within_limits(self) -> None:
        coordinator = MixedPrecisionCoordinator(1024, ["worker-a"], scale=0.01)
        worker = coordinator.make_worker("worker-a")
        self.assertEqual(coordinator.replica_state_bytes() / coordinator.full_precision_state_bytes(), 1.125)
        self.assertLessEqual(coordinator.state_resource_ratio(), STATE_BUDGET_RATIO)

        for step in range(10):
            result = coordinator.commit(
                worker.plan(f"commit-{step}", Update(f"operation-{step}", {step: 0.01}))
            )
            self.assertTrue(result.accepted)
            coordinator.sync_worker(worker)
        # A direct check documents the per-element work budget.
        self.assertEqual(coordinator.FULL_PRECISION_ELEMENT_COST, 1.0)
        self.assertEqual(coordinator.LOW_PRECISION_ELEMENT_COST, 0.5)
        self.assertEqual(coordinator.applied_delta_count, 10)
        self.assertLessEqual(coordinator.processing_ratio(), PROCESSING_BUDGET_RATIO)

    def test_worker_shares_coordinator_low_precision_state_storage(self) -> None:
        coordinator = MixedPrecisionCoordinator(8, ["worker-a"], scale=0.01)
        worker = coordinator.make_worker("worker-a")

        self.assertEqual(worker.values.buffer_info()[0], coordinator.low_precision_values.buffer_info()[0])

        result = coordinator.commit(worker.plan("commit-1", Update("operation-1", {0: 0.02})))
        self.assertTrue(result.accepted)
        self.assertEqual(worker.values.buffer_info()[0], coordinator.low_precision_values.buffer_info()[0])
        self.assertEqual(worker.values, coordinator.low_precision_values)


def double_hash(values) -> str:
    from parameter_version_ledger.hashing import double_state_hash

    return double_state_hash(values)


if __name__ == "__main__":
    unittest.main()
