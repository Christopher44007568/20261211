import torch

from sparsification import (
    SparseBlock,
    SparseTopK,
    sparse_apply_tokens,
    sparse_topk_mask,
    sparse_work_ratio,
    topk_mask,
)


def test_forward_preserves_values_and_positions():
    activations = torch.tensor([10.0, 20.0, 30.0, 40.0])
    scores = torch.tensor([0.1, 0.9, 0.5, 0.2])
    out = sparse_topk_mask(activations, scores, 2)
    assert out.tolist() == [0.0, 20.0, 30.0, 0.0]


def test_empty_activation_forward_and_backward():
    a = torch.empty(0, requires_grad=True)
    s = torch.empty(0, requires_grad=True)
    out = sparse_topk_mask(a, s, 3)
    assert out.shape == (0,)
    out.sum().backward()
    assert a.grad.shape == (0,)
    assert s.grad is None


def test_short_group_runs_full_identity_path():
    a = torch.tensor([1.0, 2.0], requires_grad=True)
    s = torch.tensor([0.4, 0.6], requires_grad=True)
    out = sparse_topk_mask(a, s, 20)
    assert out.tolist() == [1.0, 2.0]
    out.sum().backward()
    assert a.grad.tolist() == [1.0, 1.0]
    assert s.grad is None


def test_per_index_activation_gradient_and_discrete_score_input():
    a = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    s = torch.tensor([0.3, 0.8, 0.6, 0.1], requires_grad=True)
    out = sparse_topk_mask(a, s, 2)
    upstream = torch.tensor([7.0, 5.0, 6.0, 8.0])
    out.backward(upstream)
    assert a.grad.tolist() == [0.0, 5.0, 6.0, 0.0]
    assert s.grad is None


def test_straight_through_score_gradient_is_explicit_opt_in():
    a = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    s = torch.tensor([0.3, 0.8, 0.6, 0.1], requires_grad=True)
    out = sparse_topk_mask(a, s, 2, score_grad=True)
    out.backward(torch.tensor([7.0, 5.0, 6.0, 8.0]))
    assert a.grad.tolist() == [0.0, 5.0, 6.0, 0.0]
    assert s.grad.tolist() == [0.0, 5.0, 6.0, 0.0]


def test_k_zero_zeroes_output_and_activation_gradient():
    a = torch.tensor([1.0, 2.0], requires_grad=True)
    s = torch.tensor([1.0, 2.0], requires_grad=True)
    out = sparse_topk_mask(a, s, 0)
    assert out.tolist() == [0.0, 0.0]
    out.sum().backward()
    assert a.grad.tolist() == [0.0, 0.0]
    assert s.grad is None


def test_gradcheck_float64_straight_through_activation():
    a = torch.randn(8, dtype=torch.float64, requires_grad=True)
    s = torch.randn(8, dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda x: sparse_topk_mask(x, s, 3), (a,))


def test_module_wrapper_matches_function():
    layer = SparseTopK(2)
    a = torch.randn(5)
    s = torch.randn(5)
    assert torch.equal(layer(a, s), sparse_topk_mask(a, s, 2))


def test_sparse_apply_tokens_matches_dense_reference_per_index():
    torch.manual_seed(31)
    linear = torch.nn.Linear(5, 5)
    tokens = torch.randn(12, 5)
    scores = torch.randn(12)
    sparse_out = sparse_apply_tokens(tokens, scores, 4, linear)

    selected = topk_mask(scores, 4)
    dense_out = torch.zeros_like(tokens)
    dense_out[selected] = linear(tokens[selected])
    assert sparse_out.shape == dense_out.shape
    assert torch.allclose(sparse_out, dense_out, atol=1e-6)
    assert torch.all(sparse_out[~selected] == 0)


def test_sparse_apply_tokens_compact_gradient_alignment():
    torch.manual_seed(42)
    linear = torch.nn.Linear(6, 6)
    tokens = torch.randn(10, 6, requires_grad=True)
    scores = torch.randn(10)
    out = sparse_apply_tokens(tokens, scores, 3, linear)
    upstream = torch.randn_like(out)
    out.backward(upstream)

    selected = topk_mask(scores, 3)
    dense_tokens = tokens.detach().clone().requires_grad_(True)
    dense_out = torch.zeros_like(dense_tokens)
    dense_out[selected] = linear(dense_tokens[selected])
    dense_out.backward(upstream)
    assert torch.allclose(tokens.grad, dense_tokens.grad, atol=1e-6)
    assert torch.all(tokens.grad[~selected] == 0)


def test_residual_keeps_low_score_gradient_path():
    torch.manual_seed(4)
    tokens = torch.randn(10, 6, requires_grad=True)
    scores = torch.randn(10)
    linear = torch.nn.Linear(6, 6)
    out = sparse_apply_tokens(tokens, scores, 3, linear, residual=True)

    selected = topk_mask(scores, 3)
    expected = tokens.detach().clone()
    expected[selected] = expected[selected] + linear(tokens.detach()[selected])
    assert torch.allclose(out, expected, atol=1e-6)

    out.sum().backward()
    # The residual gives every token, including dropped low-score tokens, a
    # non-zero gradient path.
    assert torch.all(tokens.grad != 0)


def test_sparse_block_shape_and_residual_semantics():
    torch.manual_seed(7)
    block = SparseBlock(torch.nn.Linear(4, 4), k=2, residual=True)
    x = torch.randn(9, 4, requires_grad=True)
    scores = torch.randn(9)
    out = block(x, scores)
    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None and torch.all(x.grad != 0)


def test_work_ratio_reports_compact_batch_fraction():
    assert sparse_work_ratio(10, 4) == 0.4
    assert sparse_work_ratio(10, 20) == 1.0
    assert sparse_work_ratio(0, 2) == 0.0


def test_sparse_apply_tokens_k_zero_keeps_autograd_edge():
    x = torch.randn(5, 3, requires_grad=True)
    scores = torch.randn(5)
    out = sparse_apply_tokens(x, scores, 0, torch.nn.Identity())
    assert out.shape == x.shape
    assert torch.all(out == 0)
    out.sum().backward()
    assert x.grad is not None and torch.all(x.grad == 0)
