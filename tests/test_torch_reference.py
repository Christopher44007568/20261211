import unittest
from array import array

try:
    import torch
except Exception:  # pragma: no cover - optional dependency in minimal environments
    torch = None

from dcgn import DistributedGroupNorm, GroupPlan, build_nodes, spatial_partition
from dcgn.model import AffineParameters


@unittest.skipIf(torch is None, "PyTorch is optional for DCGN runtime")
class TorchGroupNormReferenceTests(unittest.TestCase):
    def test_native_distributed_matches_torch_groupnorm_and_autograd(self):
        torch.manual_seed(50070)
        n, c, s, groups = 3, 8, 24, 4
        eps = 1e-5
        x_t = torch.randn(n, c, s, dtype=torch.float64)
        dout_t = torch.randn(n, c, s, dtype=torch.float64)
        gamma_t = torch.full((c,), 1.125, dtype=torch.float64)
        beta_t = torch.full((c,), 0.25, dtype=torch.float64)

        layer = torch.nn.GroupNorm(
            num_groups=groups, num_channels=c, eps=eps, affine=True, dtype=torch.float64
        )
        with torch.no_grad():
            layer.weight.copy_(gamma_t)
            layer.bias.copy_(beta_t)
        y_t = layer(x_t)
        loss = (y_t * dout_t).sum()
        loss.backward()

        x = array("d", x_t.reshape(-1).tolist())
        dout = array("d", dout_t.reshape(-1).tolist())
        affine = AffineParameters(array("d", gamma_t.tolist()), array("d", beta_t.tolist()))
        plan = GroupPlan.from_num_groups(c, groups, eps=eps)
        shards = spatial_partition(
            ["torch-node-0", "torch-node-1", "torch-node-2"], n, s, [8, 9, 7]
        )
        nodes = build_nodes(shards, x, plan, s, dout)
        coordinator = DistributedGroupNorm(plan, affine, kernel="native", parallel=True)
        result = coordinator.run_batch("torch-parity", nodes, n, s)

        actual_y = torch.tensor(result.output, dtype=torch.float64).reshape(n, c, s)
        self.assertLess(torch.max(torch.abs(actual_y - y_t)).item(), 1e-10)
        actual_dgamma = torch.tensor(result.gamma_grad, dtype=torch.float64)
        actual_dbeta = torch.tensor(result.beta_grad, dtype=torch.float64)
        self.assertLess(torch.max(torch.abs(actual_dgamma - layer.weight.grad)).item(), 1e-9)
        self.assertLess(torch.max(torch.abs(actual_dbeta - layer.bias.grad)).item(), 1e-9)


if __name__ == "__main__":
    unittest.main()
