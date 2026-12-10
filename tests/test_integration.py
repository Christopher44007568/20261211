import random

import torch
from torch import nn

from sparsification import sparse_apply_selected_tokens
from sparsification.sharded import local_candidates, merge_candidates


def test_sharded_indices_drive_identical_forward_and_backward():
    torch.manual_seed(77)
    rng = random.Random(77)
    num_tokens = 96
    features = 12
    k = 30
    tokens = torch.randn(num_tokens, features)
    scores = torch.randint(0, 5, (num_tokens,)).float()
    boundaries = [0, 17, 41, 41, 70, num_tokens]
    offsets = boundaries[:-1]
    shards = [
        scores[boundaries[i] : boundaries[i + 1]]
        for i in range(len(boundaries) - 1)
    ]

    candidates = [
        local_candidates(shard, k, offset)
        for shard, offset in zip(shards, offsets)
    ]
    ordered_candidates = candidates[:]
    rng.shuffle(ordered_candidates)
    _, indices_a = merge_candidates(candidates, k)
    _, indices_b = merge_candidates(ordered_candidates, k)
    assert torch.equal(indices_a, indices_b)

    block = nn.Linear(features, features)
    upstream = torch.randn(num_tokens, features)

    x_a = tokens.clone().requires_grad_(True)
    out_a = sparse_apply_selected_tokens(x_a, indices_a, block)
    out_a.backward(upstream)

    x_b = tokens.clone().requires_grad_(True)
    out_b = sparse_apply_selected_tokens(x_b, indices_b, block)
    out_b.backward(upstream)

    assert torch.equal(out_a, out_b)
    assert torch.equal(x_a.grad, x_b.grad)

    # The selected indices are the exact support of output and gradient.
    support = torch.zeros(num_tokens, dtype=torch.bool)
    support[indices_a] = True
    assert torch.all(out_a[~support] == 0)
    assert torch.all(x_a.grad[~support] == 0)
