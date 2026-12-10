"""Correctness tests for vectorized region overlap scoring."""

import torch

from region_overlap import per_region_reference, region_overlap_score

C = 7
M = 600001


def build_case(seed=0):
    """Build one case containing every tricky region kind at once.

    region 0: no target pixels, predictions non-zero
    region 1: ordinary partial overlap
    region 2: predictions all zero while target pixels exist
    region 3: clean coverage (prediction is exactly the target mask)
    region 4: obvious overlap (strong but imperfect)
    region 5: tiny region with only 3 target pixels
    region 6: no target pixels and predictions all zero
    """
    generator = torch.Generator().manual_seed(seed)
    target = torch.randint(0, C, (M,), generator=generator)
    target[target == 0] = 1
    target[target == 5] = 1
    target[target == 6] = 1
    target[target == 2] = 1
    target[100:130] = 2
    target[7:10] = 5

    pred = torch.rand(C, M, generator=generator)
    pred[2] = 0.0
    pred[3] = (target == 3).to(pred.dtype)
    pred[4] = (target == 4).to(pred.dtype) * 0.8 + 0.05
    pred[6] = 0.0
    return pred, target


def test_vectorized_matches_reference_on_combined_case():
    pred, target = build_case()
    out = region_overlap_score(pred, target, num_regions=C)
    ref = per_region_reference(pred, target, num_regions=C)

    torch.testing.assert_close(
        out.region_scores, ref.region_scores, rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        out.score, ref.score, rtol=1e-12, atol=1e-12
    )
    assert torch.equal(out.valid_counts, ref.valid_counts)
    assert torch.equal(out.total_valid, ref.total_valid)


def test_edge_region_values():
    pred, target = build_case()
    out = region_overlap_score(pred, target, num_regions=C)

    assert out.valid_counts[0].item() == 0
    assert out.region_scores[0].item() == 0.0
    assert out.valid_counts[6].item() == 0
    assert out.region_scores[6].item() == 1.0
    assert out.valid_counts[2].item() == 30
    assert out.region_scores[2].item() == 0.0
    assert out.region_scores[3].item() == 1.0
    assert 0.0 < out.region_scores[4].item() < 1.0
    assert out.valid_counts[5].item() == 3

    inter5 = pred[5][target == 5].double().sum()
    psum5 = pred[5].double().sum()
    expected5 = 2.0 * inter5 / (psum5 + 3.0)
    torch.testing.assert_close(
        out.region_scores[5], expected5, rtol=1e-12, atol=1e-12
    )


def test_hand_computed_scores_and_gradients():
    target = torch.tensor([0, 0, 1, 1])
    pred = torch.tensor(
        [[0.5, 0.5, 0.25, 0.0], [0.125, 0.375, 0.75, 0.875]],
        requires_grad=True,
    )
    out = region_overlap_score(pred, target, num_regions=2)

    inter0, psum0, count0 = 1.0, 1.25, 2.0
    inter1, psum1, count1 = 1.625, 2.125, 2.0
    dice0 = 2 * inter0 / (psum0 + count0)
    dice1 = 2 * inter1 / (psum1 + count1)
    torch.testing.assert_close(
        out.region_scores,
        torch.tensor([dice0, dice1], dtype=torch.float64),
    )
    assert out.valid_counts.tolist() == [2, 2]
    torch.testing.assert_close(
        out.score,
        torch.tensor((dice0 + dice1) / 2, dtype=torch.float64),
    )

    out.score.backward()
    denom0 = psum0 + count0
    denom1 = psum1 + count1
    grad_inter0 = 0.5 * 2 / denom0
    grad_psum0 = 0.5 * (-2 * inter0 / denom0**2)
    grad_inter1 = 0.5 * 2 / denom1
    grad_psum1 = 0.5 * (-2 * inter1 / denom1**2)
    expected = torch.tensor(
        [
            [
                grad_inter0 + grad_psum0,
                grad_inter0 + grad_psum0,
                grad_psum0,
                grad_psum0,
            ],
            [
                grad_psum1,
                grad_psum1,
                grad_inter1 + grad_psum1,
                grad_inter1 + grad_psum1,
            ],
        ]
    )
    torch.testing.assert_close(
        pred.grad, expected, rtol=1e-6, atol=1e-7
    )


def test_gradients_match_reference_and_land_on_right_pixels():
    pred, target = build_case(seed=3)
    pred.requires_grad_(True)
    coeffs = torch.linspace(0.5, 1.5, C, dtype=torch.float64)

    out = region_overlap_score(pred, target, num_regions=C)
    loss = (out.region_scores * coeffs).sum() + 2.0 * out.score
    loss.backward()

    ref_pred = pred.detach().clone().requires_grad_(True)
    ref = per_region_reference(ref_pred, target, num_regions=C)
    ref_loss = (ref.region_scores * coeffs).sum() + 2.0 * ref.score
    ref_loss.backward()

    torch.testing.assert_close(
        pred.grad, ref_pred.grad, rtol=1e-5, atol=1e-7
    )

    pred2 = pred.detach().clone().requires_grad_(True)
    out2 = region_overlap_score(pred2, target, num_regions=C)
    out2.region_scores.sum().backward()
    grad = pred2.grad
    counts = out2.valid_counts.to(torch.float64)
    denom = out2.pred_sum.detach() + counts
    psum_only = -2.0 * out2.intersection.detach() / denom**2
    psum_only = torch.where(
        denom > 0, psum_only, torch.zeros_like(psum_only)
    )
    for region in range(C):
        off = target != region
        expected = psum_only[region].expand_as(grad[region]).to(
            grad.dtype
        )
        torch.testing.assert_close(
            grad[region][off], expected[off], rtol=1e-5, atol=1e-7
        )


def test_ignore_index_excluded_everywhere():
    pred, target = build_case(seed=5)
    target[:1000] = -100
    out = region_overlap_score(
        pred, target, num_regions=C, ignore_index=-100
    )
    ref = per_region_reference(
        pred, target, num_regions=C, ignore_index=-100
    )
    torch.testing.assert_close(
        out.region_scores, ref.region_scores, rtol=1e-12, atol=1e-12
    )
    assert torch.equal(out.valid_counts, ref.valid_counts)
    assert out.total_valid.item() == M - 1000
    assert out.valid_counts[5].item() == 0


def test_denominator_uses_valid_counts_not_tensor_size():
    target = torch.tensor([1, 1, -100, -100])
    pred = torch.tensor(
        [[0.0, 0.0, 0.9, 0.9], [0.5, 0.5, 0.0, 0.0]]
    )
    out = region_overlap_score(
        pred, target, num_regions=2, ignore_index=-100
    )
    torch.testing.assert_close(
        out.region_scores[1],
        torch.tensor(2.0 / 3.0, dtype=torch.float64),
    )
    assert out.valid_counts[0].item() == 0
    assert out.region_scores[0].item() == 1.0
    torch.testing.assert_close(
        out.score, torch.tensor(2.0 / 3.0, dtype=torch.float64)
    )


def test_no_target_at_all_is_deterministic():
    generator = torch.Generator().manual_seed(1)
    pred = torch.rand(4, 1000, generator=generator)
    target = torch.full((1000,), -100)
    out = region_overlap_score(
        pred, target, num_regions=4, ignore_index=-100
    )
    assert out.total_valid.item() == 0
    assert out.valid_counts.sum().item() == 0
    torch.testing.assert_close(out.score, out.region_scores.mean())
