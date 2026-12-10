"""Shared helpers for building sharded reference comparisons."""
from __future__ import annotations

import torch

from sharded_spectral_norm import (
    init_singular_vectors,
    power_iterate,
    reference,
)
from sharded_spectral_norm.autograd import sharded_spectral_linear
from sharded_spectral_norm.testing import make_shards, run_replicated


def converge_shards(weight, world_size, sharding_dim, n_iter=400, seed=7):
    specs, shards = make_shards(weight, world_size, sharding_dim)

    def job(rank, backend):
        spec = specs[rank]
        u, v = init_singular_vectors(spec, weight.device, weight.dtype,
                                     seed=seed)
        u, v, sigma = power_iterate(shards[rank], spec, backend, u, v, n_iter)
        return u.clone(), v.clone(), sigma.detach().clone()

    results = run_replicated(world_size, job)
    return specs, shards, results


def assembled_vectors(results, specs, sharding_dim):
    if sharding_dim == 1:
        u = results[0][0]                       # u replicated, length rows
        v = torch.cat([r[1] for r in results])  # v sharded over cols
    else:
        u = torch.cat([r[0] for r in results])  # u sharded over rows
        v = results[0][1]                       # v replicated, length cols
    return u, v


def run_linear(weight, x, world_size, sharding_dim, n_iter=0, seed=7,
               n_converge=400):
    specs, shards, conv = converge_shards(weight, world_size, sharding_dim,
                                          n_converge, seed)

    def job(rank, backend):
        spec = specs[rank]
        wl = shards[rank].clone().requires_grad_(True)
        u, v = conv[rank][0].clone(), conv[rank][1].clone()
        if sharding_dim == 1:
            s0, e0 = spec.local_start, spec.local_start + spec.local_size
            xl = x[:, s0:e0].clone().requires_grad_(True)
            gy = torch.ones(x.shape[0], spec.rows, dtype=weight.dtype)
        else:
            xl = x.clone().requires_grad_(True)
            gy = torch.ones(x.shape[0], spec.local_size,
                            dtype=weight.dtype)
        y = sharded_spectral_linear(wl, xl, spec, backend, u, v, n_iter)
        y.backward(gy)
        return y.detach(), wl.grad.detach().clone(), xl.grad.detach().clone()

    return specs, shards, conv, run_replicated(world_size, job)


def expected_local_grad_x(weight, full_gy, u, v, sigma, spec, sharding_dim):
    scale = 1.0 / float(sigma)
    if sharding_dim == 1:
        s0, e0 = spec.local_start, spec.local_start + spec.local_size
        return scale * (full_gy @ weight[:, s0:e0])
    s0, e0 = spec.local_start, spec.local_start + spec.local_size
    return scale * (full_gy[:, s0:e0] @ u[s0:e0]).unsqueeze(1) * v.unsqueeze(0)


def svd_sigma(weight):
    return reference.svd_triple(weight)[2]
