"""Autograd-aware sharded spectral-normalized linear transform.

Forward:  y = (1/sigma) W x, with sigma from distributed power iteration.
The singular vectors are iteration buffers, not learnable state, so gradients
flow through the normalized expression only:

    dW = (1/sigma) (dY x^T - u (u^T dY x^T v) v^T)
    dx = (1/sigma) dY W v

Cross-rank products use the same sum all-reduces as the forward iteration,
so local gradients equal slicing the full-machine gradient. At the numerical
zero floor (sigma == 0) the layer degenerates to the plain linear map
``Y = W x`` with the plain linear backward (identity scale).
"""
from __future__ import annotations

import torch

from .backend import CollectiveBackend
from .power_iteration import NUMERICAL_ZERO_EPS, power_iterate
from .sharding import ShardSpec


class _ShardedSpectralLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w_local, x, spec, backend, u, v, n_iter, eps):
        with torch.no_grad():
            u, v, sigma = power_iterate(
                w_local, spec, backend, u, v, n_iter, eps)
            scale = 1.0 if sigma.item() <= eps else 1.0 / float(sigma)
            if spec.sharding_dim == 1:
                # y = (1/sigma) x_local W_local^T, summed over column shards.
                wv_local = w_local @ v
                reduced = wv_local.clone()  # (rows,)
                partial = x @ w_local.t()
                backend.all_reduce_sum_(partial)  # full x W^T (batch, rows)
                y = scale * partial.to(sigma.dtype)
            else:
                # y rows are local: (1/sigma) x W_local^T, no output reduce.
                wtu_local = w_local.t() @ u
                reduced = wtu_local.clone()
                backend.all_reduce_sum_(reduced)  # full W^T u (cols,)
                y = scale * (x @ w_local.t()).to(sigma.dtype)
        ctx.spec = spec
        ctx.backend = backend
        ctx.sigma = sigma
        ctx.eps = eps
        ctx.sharding_dim = spec.sharding_dim
        ctx.save_for_backward(x, u, v, reduced, w_local)
        return y.to(w_local.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        x, u_buf, v_buf, reduced, w_local = ctx.saved_tensors
        spec, backend = ctx.spec, ctx.backend
        acc = ctx.sigma.dtype
        gy = grad_output.to(acc)
        x_acc = x.to(acc)
        u = u_buf.to(acc)
        v = v_buf.to(acc)
        scale = 1.0 if ctx.sigma.item() <= ctx.eps else 1.0 / float(ctx.sigma)

        gyx = gy.t() @ x_acc                       # local dY x^T slice
        if ctx.sharding_dim == 1:
            # c = u^T dY x^T v is a global scalar: v is column-sharded, so
            # all-reduce the per-shard partial u^T (gyx v_local).
            partial_c = (u * (gyx @ v)).sum().clone()
            backend.all_reduce_sum_(partial_c)
            grad_w = scale * (gyx - torch.outer(u, v) * partial_c)
            # x is column-sharded: dx_local = (1/sigma) gy W_local.
            grad_x = scale * (gy @ w_local.to(acc))
        else:
            # u is row-sharded: u_local^T (gyx v) is the local slice of the
            # global u^T dY x^T v scalar, so sum-all-reduce the partials.
            partial_c = (u * (gyx @ v)).sum().clone()
            backend.all_reduce_sum_(partial_c)
            grad_w = scale * (gyx - torch.outer(u, v) * partial_c)
            # dx = (1/sigma) gy (u_local v^T); v replicated on row shards.
            grad_x = scale * (gy @ u).unsqueeze(1) * v.unsqueeze(0)

        return grad_w.to(w_local.dtype), grad_x.to(x.dtype), \
            None, None, None, None, None, None


def sharded_spectral_linear(w_local, x, spec, backend, u, v,
                            n_iter=1, eps=NUMERICAL_ZERO_EPS):
    """Spectral-normalized ``W x`` on one sharded worker.

    Shapes:
      * column sharding: ``w_local`` (rows, local_cols),
        ``x`` (batch, local_cols), output (batch, rows);
      * row sharding: ``w_local`` (local_rows, cols),
        ``x`` (batch, cols), output (batch, local_rows).
    """
    flat_x = x.reshape(-1, x.shape[-1])
    y = _ShardedSpectralLinear.apply(
        w_local, flat_x, spec, backend, u, v, n_iter, eps)
    out_features = spec.rows if spec.sharding_dim == 1 else spec.local_size
    return y.reshape(*x.shape[:-1], out_features)
