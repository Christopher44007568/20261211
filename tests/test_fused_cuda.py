"""CUDA acceptance tests. Skipped automatically on CPU-only machines."""

import torch

from fused_silu_residual import fused_silu_residual
from tests.test_fused import make_noncontiguous, reference, reference_backward, tolerance


def main():
    if not torch.cuda.is_available():
        print("SKIP: CUDA not available")
        return

    device = "cuda"

    # Empty batch must not launch a read and must keep metadata.
    for dtype in (torch.float32, torch.float16):
        x = torch.empty((0, 8), dtype=dtype, device=device)
        r = torch.empty((0, 8), dtype=dtype, device=device)
        out = fused_silu_residual(x, r)
        assert out.shape == x.shape and out.numel() == 0

    # Even and odd tail widths, contiguous and strided, both dtypes.
    for dtype in (torch.float32, torch.float16):
        atol, rtol = tolerance(dtype)
        for width in (1, 2, 3, 17, 31, 33, 127, 129, 1001):
            x = torch.randn((8, width), dtype=dtype, device=device) * 3
            r = torch.randn((8, width), dtype=dtype, device=device)
            out = fused_silu_residual(x, r)
            torch.testing.assert_close(out, reference(x, r), atol=atol, rtol=rtol)

            xs = make_noncontiguous(x)
            rs = make_noncontiguous(r)
            xc, rc = xs.clone(), rs.clone()
            outs = fused_silu_residual(xs, rs)
            torch.testing.assert_close(outs, reference(xs, rs), atol=atol, rtol=rtol)
            torch.testing.assert_close(xs, xc)
            torch.testing.assert_close(rs, rc)

    # Extreme inputs and NaN propagation.
    values = [0.0, -0.0, 1e-7, -1e-7, 20.0, -20.0, 80.0, -80.0,
              float("inf"), float("-inf"), float("nan"), 65504.0, -65504.0]
    for dtype in (torch.float32, torch.float16):
        x = torch.tensor(values, dtype=dtype, device=device)
        r = torch.tensor(list(reversed(values)), dtype=dtype, device=device)
        atol, rtol = tolerance(dtype)
        torch.testing.assert_close(fused_silu_residual(x, r), reference(x, r),
                                   atol=atol, rtol=rtol, equal_nan=True)

    # Backward, contiguous and strided.
    for dtype in (torch.float32, torch.float16):
        atol, rtol = tolerance(dtype)
        x = (torch.randn((7, 33), dtype=dtype, device=device) * 3).requires_grad_()
        r = torch.randn((7, 33), dtype=dtype, device=device).requires_grad_()
        dy = torch.randn((7, 33), dtype=dtype, device=device)
        fused_silu_residual(x, r).backward(dy)
        ref_dx, _ = reference_backward(x, dy)
        torch.testing.assert_close(x.grad, ref_dx, atol=atol, rtol=rtol)
        torch.testing.assert_close(r.grad, dy, atol=atol, rtol=rtol)

        xs = make_noncontiguous(x.detach()).detach().requires_grad_()
        rs = make_noncontiguous(r.detach()).detach().requires_grad_()
        dys = make_noncontiguous(dy)
        fused_silu_residual(xs, rs).backward(dys)
        ref_dx_s, _ = reference_backward(xs, dys)
        torch.testing.assert_close(xs.grad, ref_dx_s, atol=atol, rtol=rtol)
        torch.testing.assert_close(rs.grad, dys, atol=atol, rtol=rtol)

    # Zero-stride broadcast over a single-element allocation.
    x = torch.tensor([2.5], device=device).expand(2048)
    r = torch.tensor([-1.0], device=device).expand(2048)
    assert x.stride(0) == 0
    out = fused_silu_residual(x, r)
    torch.testing.assert_close(out, reference(x, r), atol=1e-6, rtol=1e-6)

    print("PASS CUDA acceptance suite")

    # The fused call may allocate only the output tensor. Any additional
    # storage must stay below 20% of input+output storage.
    x = torch.randn((4096, 4096), dtype=torch.float16, device=device)
    r = torch.randn_like(x)
    element_bytes = 2
    output_bytes = x.numel() * element_bytes
    input_bytes = 2 * x.numel() * element_bytes
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    y = fused_silu_residual(x, r)
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()
    scratch = max(0, after - before - output_bytes)
    ratio = scratch / (input_bytes + output_bytes)
    assert ratio < 0.20, f"scratch ratio {ratio} exceeds 20%"
    print(f"PASS CUDA scratch ratio {ratio:.4%}")


if __name__ == "__main__":
    main()
