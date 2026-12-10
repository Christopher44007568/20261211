"""Numerical-fidelity tests against full-machine high-precision references."""
from __future__ import annotations

import unittest

import torch

from sharded_spectral_norm import reference
from tests._harness import (
    assembled_vectors,
    converge_shards,
    expected_local_grad_x,
    run_linear,
    svd_sigma,
)


class NumericalFidelityTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)
        self.rows, self.cols, self.batch, self.world = 24, 36, 8, 4
        self.weight = torch.randn(self.rows, self.cols, dtype=torch.float64)
        self.x = torch.randn(self.batch, self.cols, dtype=torch.float64)

    def test_sigma_matches_svd_both_shardings(self):
        true_sigma = svd_sigma(self.weight)
        for dim in (1, 0):
            _, _, conv = converge_shards(self.weight, self.world, dim,
                                         n_iter=600)
            est = conv[0][2]
            rel = abs(float(est) - float(true_sigma)) / float(true_sigma)
            self.assertLess(rel, 1e-10, f"sigma rel err {rel} for dim {dim}")

    def test_vectors_match_svd_directions(self):
        u_true, v_true, _, _ = reference.svd_triple(self.weight)
        for dim in (1, 0):
            specs, _, conv = converge_shards(self.weight, self.world, dim,
                                             n_iter=600)
            u, v = assembled_vectors(conv, specs, dim)
            self.assertLess((u.abs() - u_true.abs()).abs().max(), 1e-9)
            self.assertLess((v.abs() - v_true.abs()).abs().max(), 1e-9)

    def test_forward_and_gradients_machine_precision(self):
        true_sigma = svd_sigma(self.weight)
        full_gy = torch.ones(self.batch, self.rows, dtype=torch.float64)
        for dim in (1, 0):
            specs, shards, conv, res = run_linear(
                self.weight, self.x, self.world, dim)
            u, v = assembled_vectors(conv, specs, dim)
            ref_y = reference.reference_linear(self.weight, self.x, u, v,
                                                true_sigma)
            ref_gw, _ = reference.reference_backward(
                self.weight, self.x, full_gy, u, v, true_sigma)
            if dim == 1:
                y = res[0][0]
                gw = torch.cat([r[1] for r in res], dim=1)
                gx = torch.cat([r[2] for r in res], dim=1)
                gx_ref = torch.cat([
                    expected_local_grad_x(self.weight, full_gy, u, v,
                                          true_sigma, specs[r], dim)
                    for r in range(self.world)], dim=1)
            else:
                y = torch.cat([r[0] for r in res], dim=1)
                gw = torch.cat([r[1] for r in res], dim=0)
                gx = res[0][2]
                gx_ref = expected_local_grad_x(
                    self.weight, full_gy, u, v, true_sigma, specs[0], dim)
            self.assertLess((y - ref_y).abs().max(), 1e-9)
            self.assertLess((gw - ref_gw).abs().max(), 1e-9)
            self.assertLess((gx - gx_ref).abs().max(), 1e-9)

    def test_fp32_keeps_error_below_1e6_threshold(self):
        w32 = self.weight.to(torch.float32)
        x32 = self.x.to(torch.float32)
        true_sigma = float(svd_sigma(self.weight))
        for dim in (1, 0):
            specs, shards, conv, res = run_linear(
                w32, x32, self.world, dim, n_converge=400)
            est_sigma = float(conv[0][2])
            self.assertLess(abs(est_sigma - true_sigma) / true_sigma, 1e-6)
            if dim == 1:
                y = res[0][0]
            else:
                y = torch.cat([r[0] for r in res], dim=1)
            ref_y = reference.reference_linear(
                self.weight, self.x, *assembled_vectors(conv, specs, dim),
                true_sigma).to(torch.float32)
            rel = (y - ref_y).abs().max() / ref_y.abs().max()
            self.assertLess(float(rel), 1e-6)


if __name__ == "__main__":
    unittest.main()
