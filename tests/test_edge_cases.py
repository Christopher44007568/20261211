"""Zero vectors, rank-zero matrices, tiny singular values and odd shapes."""
from __future__ import annotations

import unittest

import torch

from sharded_spectral_norm import (
    ShardSpec,
    ShardedSpectralNorm,
    gather_shards,
    init_singular_vectors,
    normalize_vector,
    power_iterate,
    shard_tensor,
)
from sharded_spectral_norm.testing import make_shards, run_replicated


class ZeroVectorTest(unittest.TestCase):
    def test_normalize_returns_deterministic_fallback(self):
        x = torch.zeros(5, dtype=torch.float64)
        fb = torch.full((5,), 1.0 / (5 ** 0.5), dtype=torch.float64)
        out = normalize_vector(x, fallback=fb)
        self.assertTrue(torch.allclose(out, fb))
        self.assertAlmostEqual(float(out.norm()), 1.0, places=12)

    def test_zero_starting_vectors_recover_deterministically(self):
        torch.manual_seed(5)
        weight = torch.randn(8, 12, dtype=torch.float64)
        for dim in (1, 0):
            specs, shards = make_shards(weight, 3, dim)

            def job(rank, backend):
                spec = specs[rank]
                u = torch.zeros_like(init_singular_vectors(
                    spec, weight.device, weight.dtype)[0])
                v = torch.zeros_like(init_singular_vectors(
                    spec, weight.device, weight.dtype)[1])
                u, v, sigma = power_iterate(shards[rank], spec, backend,
                                            u, v, n_iter=200)
                return u.clone(), v.clone(), float(sigma)

            a = run_replicated(3, job)
            b = run_replicated(3, job)
            for ra, rb in zip(a, b):
                self.assertTrue(torch.equal(ra[0], rb[0]))
                self.assertTrue(torch.equal(ra[1], rb[1]))
                self.assertEqual(ra[2], rb[2])


class RankZeroTest(unittest.TestCase):
    def test_zero_matrix_is_identity_scale(self):
        weight = torch.zeros(6, 9, dtype=torch.float64)
        for dim in (1, 0):
            specs, shards = make_shards(weight, 3, dim)

            def job(rank, backend):
                spec = specs[rank]
                layer = ShardedSpectralNorm(spec, backend,
                                            dtype=torch.float64)
                out = layer(shards[rank])
                return out.detach(), float(layer.sigma)

            results = run_replicated(3, job)
            for out, sigma in results:
                self.assertEqual(sigma, 0.0)
                self.assertTrue(torch.equal(out, torch.zeros_like(out)))

    def test_tiny_singular_value_above_floor_still_normalizes(self):
        tiny = 1e-8
        weight = torch.zeros(4, 4, dtype=torch.float64)
        weight[0, 0] = tiny
        specs, shards = make_shards(weight, 2, 1)

        def job(rank, backend):
            spec = specs[rank]
            u, v = init_singular_vectors(spec, weight.device,
                                         weight.dtype, seed=3)
            _, _, sigma = power_iterate(shards[rank], spec, backend,
                                        u, v, n_iter=200)
            return float(sigma)

        sigmas = run_replicated(2, job)
        self.assertAlmostEqual(sigmas[0], tiny, delta=tiny * 1e-6)


class ShapeTest(unittest.TestCase):
    def test_uneven_partitions_round_trip(self):
        weight = torch.randn(7, 11, dtype=torch.float64)
        for dim in (1, 0):
            specs, shards = make_shards(weight, 4, dim)
            sizes = [s.local_size for s in specs]
            self.assertEqual(sum(sizes), 11 if dim == 1 else 7)
            rebuilt = torch.cat(shards, dim=1 if dim == 1 else 0)
            self.assertTrue(torch.equal(rebuilt, weight))
            gathered = gather_shards(shards, specs[0])
            self.assertTrue(torch.equal(gathered, weight))

    def test_skinny_and_fat_matrices(self):
        for rows, cols in ((3, 40), (40, 3)):
            weight = torch.randn(rows, cols, dtype=torch.float64)
            specs, shards = make_shards(weight, 3, 1 if cols >= rows else 0)

            def job(rank, backend):
                spec = specs[rank]
                u, v = init_singular_vectors(spec, weight.device,
                                             weight.dtype, seed=11)
                _, _, sigma = power_iterate(shards[rank], spec, backend,
                                            u, v, n_iter=300)
                return float(sigma)

            est = run_replicated(3, job)[0]
            true = torch.linalg.svdvals(weight)[0].item()
            self.assertLess(abs(est - true) / true, 1e-9)

    def test_wrong_local_shape_rejected(self):
        spec = ShardSpec(6, 9, 3, 0, sharding_dim=1)
        bad = torch.zeros(6, 4, dtype=torch.float64)
        with self.assertRaises(ValueError):
            shard_tensor(bad, spec)


if __name__ == "__main__":
    unittest.main()
