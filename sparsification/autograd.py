"""Autograd-aware sparsification primitives.

Two granularities are supported:

* :func:`sparse_topk_mask` applies an elementwise zero/one mask along the
  last dimension. It is a straight-through operation for activations: kept
  positions pass upstream gradients unchanged and dropped positions receive
  zero. The discrete top-k decision has no derivative with respect to raw
  gate scores, so that input receives ``None`` instead of a fabricated
  surrogate gradient.
* :func:`sparse_apply_tokens` compacts whole selected token rows before
  calling an expensive module. The compact batch keeps the original feature
  width, results are scattered back to the exact source rows, and autograd's
  index/gradient correspondence is provided by gather/scatter operations.

The custom mask function stores the boolean mask from forward instead of
recomputing it in backward, so gradients always use the indices that forward
actually selected. Residual outputs add the original activations untouched,
which keeps a gradient path for every low-score index.
"""

from __future__ import annotations

import torch

from .topk import deterministic_topk, topk_mask


class TopKMask(torch.autograd.Function):
    """Mask activations by an exact deterministic top-k over scores."""

    @staticmethod
    def forward(
        ctx,
        activations: torch.Tensor,
        scores: torch.Tensor,
        k: int,
        score_grad: bool,
    ):
        if activations.shape != scores.shape:
            raise ValueError(
                "activations and scores must have the same shape, got "
                f"{tuple(activations.shape)} and {tuple(scores.shape)}"
            )
        mask = topk_mask(scores.detach(), k)
        ctx.save_for_backward(mask)
        ctx.score_grad = score_grad
        return activations * mask

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (mask,) = ctx.saved_tensors
        grad_activations = grad_output * mask
        grad_scores = None
        if ctx.score_grad:
            # Explicit straight-through estimator, opt-in only. It treats the
            # frozen forward mask as a zero/one gate for the score gradient.
            grad_scores = grad_output * mask
        return grad_activations, grad_scores, None, None


def sparse_topk_mask(
    activations: torch.Tensor,
    scores: torch.Tensor,
    k: int,
    score_grad: bool = False,
) -> torch.Tensor:
    """Zero activations outside the deterministic top-k of ``scores``.

    Handles empty tensors, ``k == 0`` and short groups where ``k`` exceeds the
    group size while always preserving shape, indices and value positions.
    """
    return TopKMask.apply(activations, scores, int(k), bool(score_grad))


def sparse_apply_tokens(
    tokens: torch.Tensor,
    token_scores: torch.Tensor,
    k: int,
    fn: torch.nn.Module,
    residual: bool = False,
) -> torch.Tensor:
    """Run ``fn`` on a compact batch of the top-k scored token rows.

    Args:
        tokens: ``(num_tokens, features)`` activation tensor.
        token_scores: ``(num_tokens,)`` one score per token.
        k: number of tokens to compute. Larger ``k`` than the token count
            selects every token, and ``k == 0`` skips the call entirely.
        fn: module mapping ``(selected_tokens, features)`` to a tensor of the
            same shape.
        residual: when true, add the original tokens to the scattered result
            so dropped tokens retain their gradient through the residual path.

    Returns:
        ``(num_tokens, features)`` tensor with computed values only at the
        selected rows (plus the identity residual when requested).
    """
    if tokens.ndim != 2:
        raise ValueError(
            f"tokens must be 2-D (num_tokens, features), got {tuple(tokens.shape)}"
        )
    if token_scores.ndim != 1 or token_scores.shape[0] != tokens.shape[0]:
        raise ValueError(
            "token_scores must have shape (num_tokens,), got "
            f"{tuple(token_scores.shape)} for {tokens.shape[0]} tokens"
        )

    num_tokens = tokens.shape[0]
    k_eff = min(int(k), num_tokens)
    if k_eff == 0:
        empty_selected = torch.empty((0,), dtype=torch.long, device=tokens.device)
        return sparse_apply_selected_tokens(
            tokens, empty_selected, fn, residual=residual
        )

    _, selected = deterministic_topk(token_scores.detach(), k_eff)
    return sparse_apply_selected_tokens(
        tokens, selected, fn, residual=residual
    )


def sparse_apply_selected_tokens(
    tokens: torch.Tensor,
    selected_indices: torch.Tensor,
    fn: torch.nn.Module,
    residual: bool = False,
) -> torch.Tensor:
    """Run ``fn`` on token rows addressed by explicit global indices.

    This is the integration point for sharded selection: a worker merge can
    produce ``selected_indices`` first, and the compact forward/scatter
    backward then consume those exact indices. Indices are treated as
    non-differentiable selection metadata.
    """
    if tokens.ndim != 2:
        raise ValueError(
            f"tokens must be 2-D (num_tokens, features), got {tuple(tokens.shape)}"
        )
    if selected_indices.ndim != 1 or selected_indices.dtype != torch.long:
        raise ValueError(
            "selected_indices must be a 1-D int64 tensor, got "
            f"shape {tuple(selected_indices.shape)} dtype {selected_indices.dtype}"
        )

    num_tokens, features = tokens.shape
    output = torch.zeros_like(tokens)
    if selected_indices.numel() == 0:
        if residual:
            return tokens + output
        return tokens * output

    if bool(torch.any(selected_indices < 0)) or bool(
        torch.any(selected_indices >= num_tokens)
    ):
        raise IndexError("selected_indices contains an out-of-range token index")

    compact_input = tokens[selected_indices]
    compact_result = fn(compact_input)
    if compact_result.shape != compact_input.shape:
        raise ValueError(
            "fn must preserve the compact token shape "
            f"{tuple(compact_input.shape)}, got {tuple(compact_result.shape)}"
        )

    # Unique row indices make scatter_add equivalent to index assignment while
    # keeping autograd support and exact source-to-output index correspondence.
    output.scatter_add_(
        0,
        selected_indices.view(-1, 1).expand(-1, features),
        compact_result,
    )
    if residual:
        return tokens + output
    return output


def sparse_work_ratio(num_items: int, k: int) -> float:
    """Fraction of items passed to the expensive sparse computation."""
    if num_items <= 0:
        return 0.0
    return min(int(k), int(num_items)) / float(num_items)


class SparseTopK(torch.nn.Module):
    """Module wrapper around :func:`sparse_topk_mask`."""

    def __init__(self, k: int, score_grad: bool = False):
        super().__init__()
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        self.k = int(k)
        self.score_grad = bool(score_grad)

    def forward(self, activations: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        return sparse_topk_mask(activations, scores, self.k, self.score_grad)

    def extra_repr(self) -> str:
        return f"k={self.k}, score_grad={self.score_grad}"
