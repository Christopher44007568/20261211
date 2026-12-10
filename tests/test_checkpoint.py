"""Resume identity: bit-identical trajectories and topology drift rejection."""
from __future__ import annotations
import io
import unittest

import torch

from sharded_spectral_norm import (
    ShardSpec,
    ShardedSpectralNorm,
    StateMismatchError,
)
from sharded_spectral_norm.testing import make_shards, run_replicated


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(99)
        self.weight = torch.randn(10, 16, dtype=torch.float64)
        self.world = 3

    def _trajectory(self, shards, specs, initial_state=None, steps=5):
        def job(rank, backend):
            spec = specs[rank]
            layer = ShardedSpectralNorm(spec, backend,
                                        n_power_iterations=1,
                                        dtype=torch.float64)
            if initial_state is not None:
                layer.load_state_dict(initial_state[rank])
            outs = []
            for _ in range(steps):
                outs.append(layer(shards[rank]).clone())
            return outs, layer.state_dict()
        return run_replicated(self.world, job)

    def test_resume_reproduces_trajectory_bit_for_bit(self):
        for dim in (1, 0):
            specs, shards = make_shards(self.weight, self.world, dim)
            # uninterrupted reference trajectory
            full = self._trajectory(shards, specs, steps=6)
            # checkpoint captured after 3 steps, then resume for 3 more
            head = self._trajectory(shards, specs, steps=3)
            states = [r[1] for r in head]
            resumed = self._trajectory(shards, specs, states, steps=3)
            # resumed steps 0..2 must equal uninterrupted steps 3..5
            for r in range(self.world):
                for a, b in zip(full[r][0][3:], resumed[r][0]):
                    self.assertTrue(torch.equal(a, b),
                                    f"dim {dim} rank {r} trajectory drifted")

    def test_checkpoint_roundtrip_preserves_buffers(self):
        specs, shards = make_shards(self.weight, self.world, 1)

        def job(rank, backend):
            spec = specs[rank]
            layer = ShardedSpectralNorm(spec, backend, dtype=torch.float64)
            layer(shards[rank])
            buf = io.BytesIO()
            torch.save(layer.state_dict(), buf)
            buf.seek(0)
            restored = torch.load(buf, weights_only=False)
            layer2 = ShardedSpectralNorm(spec, backend, dtype=torch.float64)
            layer2.load_state_dict(restored)
            return (layer.u - layer2.u).abs().max().item(), \
                (layer.v - layer2.v).abs().max().item()

        du, dv = run_replicated(self.world, job)[0]
        self.assertEqual(du, 0.0)
        self.assertEqual(dv, 0.0)

    def test_shape_or_topology_change_is_rejected(self):
        specs, shards = make_shards(self.weight, self.world, 1)

        def job(rank, backend):
            spec = specs[rank]
            layer = ShardedSpectralNorm(spec, backend, dtype=torch.float64)
            layer(shards[rank])
            return layer.state_dict()

        states = run_replicated(self.world, job)
        # same buffers, different logical columns -> must refuse, not reshape
        changed = ShardSpec(10, 18, self.world, 0, sharding_dim=1)
        layer = ShardedSpectralNorm(changed,
                                    _IdleBackend(self.world, 0),
                                    dtype=torch.float64)
        with self.assertRaises(StateMismatchError):
            layer.load_state_dict(states[0])


class _IdleBackend:
    def __init__(self, world_size, rank):
        self._w, self._r = world_size, rank

    @property
    def rank(self):
        return self._r

    @property
    def world_size(self):
        return self._w

    def all_reduce_sum_(self, tensor):
        return tensor


if __name__ == "__main__":
    unittest.main()
