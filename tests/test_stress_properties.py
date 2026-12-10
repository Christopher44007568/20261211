"""Property-style randomized checks for exactness and gradient alignment."""

import random

import torch
from torch import nn

from sparsification import deterministic_topk, sparse_apply_tokens, topk_mask
from sparsification.sharded import local_candidates, merge_candidates


def test_sharded_exact_under_ties_empty_shards_and_reordering():
    rng = random.Random(0)
    torch.manual_seed(0)
    pool = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0])

    for trial in range(300):
        n = rng.randint(1, 500)
        n_workers = rng.randint(1, 8)
        full = pool[torch.randint(0, pool.numel(), (n,))]
        cuts = sorted(rng.sample(range(1, n), min(n_workers - 1, n - 1)))
        bounds = [0] + cuts + [n]
        offsets = bounds[:-1]
        shards = [full[bounds[i] : bounds[i + 1]] for i in range(len(bounds) - 1)]
        k = rng.randint(0, n)

        expected_values, expected_idx = deterministic_topk(full, k)
        candidates = [
            local_candidates(shard, k, offset)
            for shard, offset in zip(shards, offsets)
        ]
        rng.shuffle(candidates)
        values, indices = merge_candidates(candidates, k)

        assert indices.numel() == len(set(indices.tolist()))
        assert indices.tolist() == expected_idx.tolist()
        assert torch.allclose(values, expected_values)


def test_sparse_token_gradient_matches_dense_reference():
    torch.manual_seed(1)
    for trial in range(100):
        n = torch.randint(1, 40, (1,)).item()
        features = torch.randint(1, 12, (1,)).item()
        k = torch.randint(0, n + 3, (1,)).item()
        linear = nn.Linear(features, features)
        x = torch.randn(n, features, requires_grad=True)
        scores = torch.randn(n)
        out = sparse_apply_tokens(x, scores, k, linear)
        selected = topk_mask(scores, min(k, n))

        if k == 0:
            assert torch.all(out == 0)
            assert out.requires_grad
            out.sum().backward()
            assert torch.all(x.grad == 0)
            continue

        upstream = torch.randn_like(out)
        out.backward(upstream)

        dense_x = x.detach().clone().requires_grad_(True)
        row_mask = selected.unsqueeze(1)
        dense_out = linear(dense_x * row_mask) * row_mask
        dense_out.backward(upstream)

        assert torch.allclose(x.grad, dense_x.grad, atol=1e-6)
        assert torch.allclose(out, dense_out, atol=1e-6)
        assert torch.all(out[~selected] == 0)
