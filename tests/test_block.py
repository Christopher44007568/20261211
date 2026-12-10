import torch

from sparsification import GatedTopK, SparseBlock, TokenGate, topk_mask


def test_gated_topk_forward_and_gate_gradient():
    torch.manual_seed(11)
    layer = GatedTopK(features=8, k=3, score_grad=True)
    x = torch.randn(4, 8, requires_grad=True)
    out = layer(x)
    assert out.shape == x.shape
    kept_per_row = (out != 0).sum(dim=-1)
    assert kept_per_row.tolist() == [3, 3, 3, 3]

    out.sum().backward()
    assert x.grad is not None
    assert layer.gate.weight.grad is not None
    assert layer.gate.weight.grad.shape == layer.gate.weight.shape

    strict_layer = GatedTopK(features=8, k=3)
    strict_out = strict_layer(torch.randn(4, 8))
    strict_out.sum().backward()
    assert strict_layer.gate.weight.grad is None


def test_gated_selection_is_stable_with_ties():
    layer = GatedTopK(features=4, k=2)
    x = torch.zeros(2, 4)
    torch.nn.init.zeros_(layer.gate.weight)
    torch.nn.init.zeros_(layer.gate.bias)
    mask = layer.selection_mask(x)
    assert mask.tolist() == [[True, True, False, False]] * 2


def test_token_gate_returns_one_score_per_token():
    gate = TokenGate(features=6)
    tokens = torch.randn(7, 6)
    scores = gate(tokens)
    assert scores.shape == (7,)


def test_sparse_block_external_scores_support_and_gradient():
    torch.manual_seed(5)
    block = SparseBlock(torch.nn.Linear(6, 6), k=2, residual=False)
    x = torch.randn(5, 6, requires_grad=True)
    scores = torch.randn(5)
    out = block(x, scores)
    out.sum().backward()

    support = topk_mask(scores, 2)
    assert out.shape == x.shape
    assert torch.all(out[~support] == 0)
    assert support.sum().item() == 2
    assert x.grad is not None
    assert torch.all(x.grad[~support] == 0)


def test_sparse_block_with_learned_gate():
    torch.manual_seed(8)
    gate = TokenGate(4)
    block = SparseBlock(torch.nn.Linear(4, 4), k=3, gate=gate)
    x = torch.randn(8, 4, requires_grad=True)
    out = block(x)
    assert out.shape == x.shape
    out.sum().backward()
    # Token selection is discrete and does not backprop into the gate.
    assert gate.projection.weight.grad is None
    gate(x.detach()).sum().backward()
    assert gate.projection.weight.grad is not None
    assert x.grad is not None


def test_sparse_block_empty_tokens_forward_and_backward():
    block = SparseBlock(torch.nn.Linear(4, 4), k=2)
    x = torch.empty((0, 4), requires_grad=True)
    scores = torch.empty(0)
    out = block(x, scores)
    assert out.shape == (0, 4)
    out.sum().backward()
    assert x.grad is not None and x.grad.shape == (0, 4)
