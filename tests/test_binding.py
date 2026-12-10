import unittest
from types import SimpleNamespace

import torch

from advbind.identity import deterministic_signs
from advbind.binding import BindingError, verify_step_binding
from advbind.plan import make_shard_plan


class BindingVerificationTests(unittest.TestCase):
    def setUp(self):
        self.n = 8
        self.workers = 2
        self.dim = 4
        self.epsilon = 0.05
        self.seed = 20261211
        self.plan = make_shard_plan(self.n, self.workers, step=1, seed=20261211)
        signs = deterministic_signs(
            self.seed,
            generation_step=1,
            sample_ids=list(range(self.n)),
            dim=self.dim,
            domain=3,
        )
        self.expected = self.epsilon * torch.from_numpy(signs).to(torch.float64)

    def _result(self, rank, delta=None, sample_ids=None):
        shard = self.plan.shard_for_rank(rank)
        ids = shard.sample_ids if sample_ids is None else sample_ids
        if delta is None:
            delta = self.expected[torch.from_numpy(ids)].clone()
        return SimpleNamespace(
            rank=rank,
            sample_ids=ids,
            worker_pid=1000 + rank,
            used_delta=delta,
        )

    def test_matching_identity_owner_and_delta_passes(self):
        results = [self._result(rank) for rank in range(self.workers)]
        audit = verify_step_binding(
            plan=self.plan,
            results=results,
            expected_delta_by_id=self.expected,
            epsilon=self.epsilon,
        )
        self.assertTrue(audit.ok)
        self.assertEqual(audit.observed_samples, self.n)
        self.assertEqual(len(audit.records), self.n)

    def test_swapped_delta_is_rejected(self):
        bad_delta = self.expected[torch.from_numpy(self.plan.shard_for_rank(0).sample_ids)].clone()
        # Swap the first two rows while keeping the reported sample order.
        bad_delta[0], bad_delta[1] = bad_delta[1].clone(), bad_delta[0].clone()
        results = [self._result(0, delta=bad_delta), self._result(1)]
        with self.assertRaises(BindingError):
            verify_step_binding(
                plan=self.plan,
                results=results,
                expected_delta_by_id=self.expected,
                epsilon=self.epsilon,
            )

    def test_wrong_worker_owner_is_rejected(self):
        shard0_ids = self.plan.shard_for_rank(0).sample_ids
        # Report rank 1 for samples planned on rank 0.
        result = self._result(1, sample_ids=shard0_ids)
        with self.assertRaises(BindingError):
            verify_step_binding(
                plan=self.plan,
                results=[result],
                expected_delta_by_id=None,
                epsilon=self.epsilon,
            )

    def test_reduced_amplitude_is_rejected(self):
        reduced = self.expected[torch.from_numpy(self.plan.shard_for_rank(0).sample_ids)].clone()
        reduced.mul_(0.5)
        results = [self._result(0, delta=reduced), self._result(1)]
        with self.assertRaises(BindingError):
            verify_step_binding(
                plan=self.plan,
                results=results,
                expected_delta_by_id=self.expected,
                epsilon=self.epsilon,
                amplitude_tolerance=1e-12,
            )


if __name__ == "__main__":
    unittest.main()
