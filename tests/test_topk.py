import torch

from sparsification import deterministic_topk, topk_mask, topk_values


def test_ties_resolved_by_ascending_index():
    scores = torch.tensor([0.5, 0.9, 0.9, 0.9, 0.1, 0.9])
    values, idx = deterministic_topk(scores, 3)
    assert idx.tolist() == [1, 2, 3]
    assert torch.allclose(values, torch.tensor([0.9, 0.9, 0.9]))


def test_exact_selection_against_brute_force():
    torch.manual_seed(0)
    scores = torch.randn(257)
    k = 31
    _, idx = deterministic_topk(scores, k)
    ordered = sorted(
        ((float(s), i) for i, s in enumerate(scores.tolist())),
        key=lambda pair: (-pair[0], pair[1]),
    )
    expected = [i for _, i in ordered[:k]]
    assert idx.tolist() == expected

    # Every kept pair dominates every dropped pair under the total order.
    kept = set(idx.tolist())
    kept_pairs = [(float(scores[i]), i) for i in idx.tolist()]
    dropped_pairs = [
        (float(scores[i]), i) for i in range(scores.numel()) if i not in kept
    ]
    worst_kept = min(kept_pairs, key=lambda pair: (-pair[0], pair[1]))
    for pair in dropped_pairs:
        assert (-worst_kept[0], worst_kept[1]) <= (-pair[0], pair[1])


def test_empty_and_zero_k():
    empty = torch.empty(0)
    v, i = deterministic_topk(empty, 4)
    assert v.shape == (0,) and i.shape == (0,)

    v, i = deterministic_topk(torch.tensor([1.0, 2.0]), 0)
    assert v.shape == (0,) and i.shape == (0,)

    mask = topk_mask(torch.empty(0), 2)
    assert mask.shape == (0,) and mask.dtype == torch.bool


def test_short_tail_keeps_all_items():
    scores = torch.tensor([3.0, 1.0, 2.0])
    v, i = deterministic_topk(scores, 10)
    assert i.tolist() == [0, 2, 1]
    assert v.tolist() == [3.0, 2.0, 1.0]


def test_grouped_mask_is_index_stable():
    scores = torch.tensor(
        [
            [0.2, 0.2, 0.2, 0.2],
            [0.9, 0.1, 0.9, 0.8],
        ]
    )
    mask = topk_mask(scores, 2)
    assert mask.tolist() == [[True, True, False, False], [True, False, True, False]]
    assert mask.shape == scores.shape

    values, idx = topk_values(scores, 2)
    assert idx.tolist() == [[0, 1], [0, 2]]
    assert values.shape == (2, 2)


def test_grouped_mask_short_group_selects_every_position():
    scores = torch.tensor([[0.4, 0.2], [0.1, 0.9]])
    mask = topk_mask(scores, 10)
    assert mask.tolist() == [[True, True], [True, True]]
    values, idx = topk_values(scores, 10)
    assert idx.tolist() == [[0, 1], [1, 0]]
    assert values.shape == (2, 2)


def test_determinism_across_repeated_runs():
    torch.manual_seed(123)
    scores = torch.randint(0, 4, (1000,)).float()
    first = deterministic_topk(scores, 100)[1]
    for _ in range(20):
        assert torch.equal(deterministic_topk(scores, 100)[1], first)
