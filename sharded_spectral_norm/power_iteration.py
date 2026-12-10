"""Distributed power iteration for the top singular triple.

The math is a literal translation of the single-process iteration

    v <- normalize(W^T u),   u <- normalize(W v),   sigma = u^T W v

onto sharded workers. Every cross-worker quantity is combined with sum
all-reduces so that, bit-for-bit on identical inputs, the converged vectors
and singular value match an all-gathered single-process run.

Numerical conventions (documented and shared with the reference module):

* squared-norm reductions accumulate in float64 whenever the storage dtype is
  lower precision, so fp32 weights still get a high-precision sigma;
* an exactly (or numerically) zero vector is replaced by a deterministic unit
  vector ``e0 / sqrt(d)`` - no RNG inside the iteration, hence no cross-worker
  divergence and no dependence on per-worker random streams;
* when the estimated singular value is at the numerical-zero floor the matrix
  is treated as rank zero (sigma sentinel 0.0); the linear layer then applies
  an identity scale instead of dividing by zero.
"""
from __future__ import annotations

import torch

from .backend import CollectiveBackend
from .sharding import ShardSpec

NUMERICAL_ZERO_EPS = 1e-12


def _acc_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in (torch.float16, torch.bfloat16, torch.float32):
        return torch.float64
    return dtype


def _fallback_unit(length: int, full_length: int, offset: int,
                   dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    out = torch.zeros(length, dtype=dtype, device=device)
    if offset == 0 and length > 0:
        out[0] = 1.0 / (full_length ** 0.5)
    return out


def normalize_vector(
    x: torch.Tensor,
    *,
    global_norm: "torch.Tensor | None" = None,
    eps: float = NUMERICAL_ZERO_EPS,
    fallback: "torch.Tensor | None" = None,
    out_dtype: "torch.dtype | None" = None,
) -> torch.Tensor:
    """L2-normalize ``x`` in accumulation precision.

    ``global_norm`` is an already-reduced scalar norm. When it is at the zero
    floor, ``fallback`` (a deterministic unit vector) is returned instead.
    """
    acc_dtype = _acc_dtype(x.dtype)
    x_acc = x.to(acc_dtype)
    if global_norm is None:
        global_norm = torch.sqrt((x_acc * x_acc).sum())
    if bool(global_norm.item()) <= eps:
        if fallback is None:
            raise ValueError("zero vector encountered without a fallback vector")
        result = fallback.to(acc_dtype)
    else:
        result = x_acc / global_norm
    return result if out_dtype is None else result.to(out_dtype)


def init_singular_vectors(
    spec: ShardSpec,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create unit-norm starting vectors with the correct shard layout.

    Replicated vectors are generated from the same seed on every rank, so they
    are guaranteed identical without any communication.
    """
    acc_dtype = _acc_dtype(dtype)
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rand_unit(length: int) -> torch.Tensor:
        vec = torch.randn(length, generator=g, dtype=acc_dtype)
        norm = torch.sqrt((vec * vec).sum())
        return vec / norm

    if spec.sharding_dim == 1:
        u = rand_unit(spec.rows).to(device)
        v_full = rand_unit(spec.cols).to(device)
        start = spec.local_start
        v = v_full[start:start + spec.local_size].to(dtype).contiguous()
        return u.to(dtype), v

    v = rand_unit(spec.cols).to(device).to(dtype)
    u_full = rand_unit(spec.rows).to(device)
    start = spec.local_start
    u = u_full[start:start + spec.local_size].to(dtype).contiguous()
    return u, v


def _global_normalize(
    local: torch.Tensor, full_length: int, local_start: int,
    backend: CollectiveBackend, eps: float, out_dtype: torch.dtype,
) -> torch.Tensor:
    local_sq = (local.to(torch.float64) ** 2).sum().clone()
    backend.all_reduce_sum_(local_sq)
    norm = torch.sqrt(local_sq)
    fallback = _fallback_unit(local.numel(), full_length, local_start,
                              torch.float64, local.device)
    return normalize_vector(local, global_norm=norm, eps=eps,
                            fallback=fallback, out_dtype=out_dtype)


def power_iterate(
    w_local: torch.Tensor,
    spec: ShardSpec,
    backend: CollectiveBackend,
    u: torch.Tensor,
    v: torch.Tensor,
    n_iter: int,
    eps: float = NUMERICAL_ZERO_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run ``n_iter`` power-iteration rounds on the sharded matrix.

    ``u`` and ``v`` are buffers following the layout implied by ``spec``:

    * column sharding: ``u`` replicated (rows,), ``v`` sharded (local cols,);
    * row sharding:    ``v`` replicated (cols,), ``u`` sharded (local rows,).

    Returns the updated ``u``, ``v`` (same dtypes as the inputs) and the
    scalar sigma in accumulation precision. Buffers are updated in place where
    their dtype permits it and are also returned for convenience.
    """
    if n_iter < 0:
        raise ValueError("n_iter must be non-negative")
    device = w_local.device
    # GEMMs run in the weight's native dtype (fp32 stays fp32, which keeps the
    # sharded path compute-bound rather than paying a 2-3x fp64 GEMM penalty);
    # only the cross-worker norm reductions and the scalar sigma accumulate in
    # float64, which is where fp32 rounding would otherwise dominate.
    u_acc = u.clone()
    v_acc = v.clone()
    w = w_local

    if spec.sharding_dim == 1:
        u_acc, v_acc, sigma = _iterate_columns(
            w, spec, backend, u_acc, v_acc, n_iter, eps, device)
    else:
        u_acc, v_acc, sigma = _iterate_rows(
            w, spec, backend, u_acc, v_acc, n_iter, eps, device)

    u.copy_(u_acc)
    v.copy_(v_acc)
    return u, v, sigma


def _iterate_columns(w, spec, backend, u, v, n_iter, eps, device):
    for _ in range(n_iter):
        v_proj = w.t() @ u
        v = _global_normalize(v_proj, spec.cols, spec.local_start, backend,
                              eps, out_dtype=v.dtype)
        z_local = w @ v
        backend.all_reduce_sum_(z_local)
        z_norm = torch.sqrt((z_local.to(torch.float64) ** 2).sum())
        fallback = _fallback_unit(spec.rows, spec.rows, 0, u.dtype, device)
        u = normalize_vector(z_local, global_norm=z_norm, eps=eps,
                             fallback=fallback, out_dtype=u.dtype)
    # Fuse the final projection W v (needed for sigma) with the power-iteration
    # output in a single collective: sigma is the replicated dot u . (W v).
    wv = (w @ v).clone()
    backend.all_reduce_sum_(wv)
    sigma = (u.to(torch.float64) * wv.to(torch.float64)).sum().clone()
    sigma = _zero_floor(sigma, eps)
    return u, v, sigma


def _iterate_rows(w, spec, backend, u, v, n_iter, eps, device):
    for _ in range(n_iter):
        u_proj = w @ v
        u = _global_normalize(u_proj, spec.rows, spec.local_start, backend,
                              eps, out_dtype=u.dtype)
        x_local = w.t() @ u
        backend.all_reduce_sum_(x_local)
        x_norm = torch.sqrt((x_local.to(torch.float64) ** 2).sum())
        fallback = _fallback_unit(spec.cols, spec.cols, 0, v.dtype, device)
        v = normalize_vector(x_local, global_norm=x_norm, eps=eps,
                             fallback=fallback, out_dtype=v.dtype)
    wtu = (w.t() @ u).clone()
    backend.all_reduce_sum_(wtu)
    sigma = (v.to(torch.float64) * wtu.to(torch.float64)).sum().clone()
    sigma = _zero_floor(sigma, eps)
    return u, v, sigma


def _zero_floor(sigma: torch.Tensor, eps: float) -> torch.Tensor:
    if bool(sigma.item()) <= eps:
        return torch.zeros_like(sigma)
    return sigma
