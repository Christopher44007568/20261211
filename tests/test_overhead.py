"""Persistent-state budget and cross-worker estimator consistency."""
from __future__ import annotations

import unittest

import torch

from sharded_spectral_norm import (
    ShardedSpectralNorm,
    init_singular_vectors,
    power_iterate,
)
from sharded_spectral_norm.testing import make_shards, run_replicated


def _tensor_bytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


class StateOverheadTest(unittest.TestCase):
    def test_extra_state_within_30_percent_for_typical_shapes(self):
        cases = [(512, 1024, 8, 1), (1024, 2048, 8, 1),
                 (768, 768, 6, 1), (2048, 1024, 8, 0)]
        for rows, cols, world, dim in cases:
            weight = torch.randn(rows, cols, dtype=torch.float32)
            specs, shards = make_shards(weight, world, dim)

            def job(rank, backend):
                spec = specs[rank]
                layer = ShardedSpectralNorm(spec, backend,
                                            dtype=torch.float32)
                weight_bytes = _tensor_bytes(shards[rank])
                extra = _tensor_bytes(layer.u) + _tensor_bytes(layer.v) \
                    + _tensor_bytes(layer.sigma)
                return extra, weight_bytes

            extra, weight_bytes = run_replicated(world, job)[0]
            ratio = extra / weight_bytes
            self.assertLessEqual(
                ratio, 0.30,
                f"state overhead {ratio:.3f} exceeds 0.30 for "
                f"{(rows, cols, world, dim)}")

    def test_replicated_vectors_identical_across_workers(self):
        torch.manual_seed(0)
        weight = torch.randn(16, 20, dtype=torch.float64)
        for dim in (1, 0):
            specs, shards = make_shards(weight, 4, dim)

            def job(rank, backend):
                spec = specs[rank]
                u, v = init_singular_vectors(spec, weight.device,
                                             weight.dtype, seed=4)
                u, v, sigma = power_iterate(shards[rank], spec, backend,
                                            u, v, n_iter=150)
                return u.clone(), v.clone(), float(sigma)

            res = run_replicated(4, job)
            sigmas = {r[2] for r in res}
            self.assertEqual(len(sigmas), 1)
            if dim == 1:
                us = [r[0] for r in res]
                for u in us[1:]:
                    self.assertTrue(torch.equal(us[0], u))
            else:
                vs = [r[1] for r in res]
                for v in vs[1:]:
                    self.assertTrue(torch.equal(vs[0], v))


if __name__ == "__main__":
    unittest.main()
