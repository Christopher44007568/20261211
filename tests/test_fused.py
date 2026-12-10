import math

import torch

from fused_silu_residual import fused_silu_residual


def reference(x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    # The reference performs the same math in float32 to expose any kernel
    # precision issue rather than borrowing the kernel's rounding.
    x32 = x.to(torch.float32)
    r32 = residual.to(torch.float32)
    return (x32 * torch.sigmoid(x32) + r32).to(x.dtype)


def reference_backward(x: torch.Tensor, grad_output: torch.Tensor):
    x32 = x.detach().to(torch.float32).requires_grad_(True)
    r32 = torch.zeros_like(x32, requires_grad=True)
    y = x32 * torch.sigmoid(x32) + r32
    y.backward(grad_output.to(torch.float32))
    return x32.grad.to(x.dtype), grad_output.clone()


def tolerance(dtype):
    # float32 accumulation is held to the strict 1e-6 acceptance bound. Half
    # precision storage has roughly 1e-3 relative resolution, so the storage
    # tolerance follows the dtype while the float32 kernel math is exact.
    return (1e-6, 1e-6) if dtype == torch.float32 else (2e-3, 2e-3)


def check_forward(shape, dtype, device, make_strided=False, transpose=False):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=dtype, device=device) * 3.0
    residual = torch.randn(shape, dtype=dtype, device=device)

    if make_strided:
        x = make_noncontiguous(x)
        residual = make_noncontiguous(residual)
    if transpose:
        x = x.T
        residual = residual.T

    x_copy = x.clone()
    r_copy = residual.clone()
    out = fused_silu_residual(x, residual)
    ref = reference(x, residual)

    atol, rtol = tolerance(dtype)
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x, x_copy)
    torch.testing.assert_close(residual, r_copy)


def make_noncontiguous(t: torch.Tensor) -> torch.Tensor:
    # Interleave padding columns so every row has a non-unit leading stride.
    if t.dim() == 1:
        padded = torch.empty((t.numel() * 2,), dtype=t.dtype, device=t.device)
        padded[0::2] = t
        return padded[0::2]
    rows, cols = t.shape[-2], t.shape[-1]
    padded = torch.empty((*t.shape[:-2], rows, cols * 2),
                         dtype=t.dtype, device=t.device)
    padded[..., 0::2] = t
    return padded[..., 0::2]


def check_backward(shape, dtype, device, make_strided=False):
    torch.manual_seed(1)
    x = torch.randn(shape, dtype=dtype, device=device) * 3.0
    residual = torch.randn(shape, dtype=dtype, device=device)
    grad_output = torch.randn(shape, dtype=dtype, device=device)

    x_view = make_noncontiguous(x) if make_strided else x
    r_view = make_noncontiguous(residual) if make_strided else residual
    x_view = x_view.detach().requires_grad_(True)
    r_view = r_view.detach().requires_grad_(True)
    dy = make_noncontiguous(grad_output) if make_strided else grad_output

    out = fused_silu_residual(x_view, r_view)
    out.backward(dy)

    ref_dx, ref_dr = reference_backward(x_view, dy)
    atol, rtol = tolerance(dtype)
    torch.testing.assert_close(x_view.grad, ref_dx, atol=atol, rtol=rtol)
    torch.testing.assert_close(r_view.grad, dy, atol=atol, rtol=rtol)


def test_empty_batch():
    for dtype in (torch.float32, torch.float16):
        x = torch.empty((0, 8), dtype=dtype)
        r = torch.empty((0, 8), dtype=dtype)
        out = fused_silu_residual(x, r)
        assert out.shape == x.shape
        assert out.dtype == dtype
        assert out.numel() == 0
        gx, gr = torch.autograd.grad(
            fused_silu_residual(x.requires_grad_(), r.requires_grad_()),
            (x, r),
            grad_outputs=torch.empty_like(x),
            allow_unused=False,
        )
        assert gx.shape == x.shape and gr.shape == r.shape


def test_shapes_and_tails():
    # Even and odd last widths and non-power-of-two tail dimensions.
    for width in (1, 2, 3, 7, 8, 15, 16, 17, 31, 33, 127, 128, 129, 1001):
        for rows in (1, 2, 3, 5):
            check_forward((rows, width), torch.float32, "cpu")


def test_half_precision():
    for width in (1, 17, 33, 257):
        check_forward((4, width), torch.float16, "cpu")


def test_noncontiguous():
    for dtype in (torch.float32, torch.float16):
        check_forward((6, 33), dtype, "cpu", make_strided=True)
        check_forward((8, 16), dtype, "cpu", transpose=True)


def test_extreme_inputs():
    values = [
        0.0,
        -0.0,
        1e-7,
        -1e-7,
        20.0,
        -20.0,
        80.0,
        -80.0,
        float("inf"),
        float("-inf"),
        65504.0,
        -65504.0,
    ]
    for dtype in (torch.float32, torch.float16):
        x = torch.tensor(values, dtype=dtype)
        r = torch.tensor(list(reversed(values)), dtype=dtype)
        out = fused_silu_residual(x, r)
        ref = reference(x, r)
        atol, rtol = tolerance(dtype)
        torch.testing.assert_close(out, ref, atol=atol, rtol=rtol, equal_nan=True)


def test_nan_propagation():
    for dtype in (torch.float32, torch.float16):
        x = torch.tensor([float("nan"), 1.0, float("nan"), -float("nan")], dtype=dtype)
        r = torch.tensor([2.0, float("nan"), float("nan"), 0.0], dtype=dtype)
        out = fused_silu_residual(x, r)
        ref = reference(x, r)
        torch.testing.assert_close(out, ref, equal_nan=True,
                                   atol=1e-6, rtol=1e-6)


def test_empty_storage_data_ptr():
    # Empty and zero-stride tensors must never force an out-of-bounds read.
    x = torch.empty((0,), dtype=torch.float32)
    r = torch.empty((0,), dtype=torch.float32)
    out = fused_silu_residual(x, r)
    assert out.numel() == 0
    # Scalar broadcast with zero stride: storage holds exactly one element.
    x0 = torch.tensor([3.0], dtype=torch.float32).expand(1024)
    r0 = torch.tensor([-1.5], dtype=torch.float32).expand(1024)
    assert x0.stride(0) == 0 and r0.stride(0) == 0
    out = fused_silu_residual(x0, r0)
    expected = torch.full((1024,), torch.sigmoid(torch.tensor(3.0)).item() * 3.0 - 1.5)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)


def test_backward_paths():
    for dtype in (torch.float32, torch.float16):
        check_backward((7, 33), dtype, "cpu")
        check_backward((7, 33), dtype, "cpu", make_strided=True)


def test_inputs_unchanged():
    x = torch.randn(129, dtype=torch.float16)
    r = torch.randn(129, dtype=torch.float16)
    x0, r0 = x.clone(), r.clone()
    _ = fused_silu_residual(x, r)
    torch.testing.assert_close(x, x0)
    torch.testing.assert_close(r, r0)


def test_zero_stride_broadcast():
    # A zero stride means the same element is read for every coordinate. The
    # kernel must stay in bounds instead of scaling an index by zero in a way
    # that walks past the storage.
    x_scalar = torch.randn(1, dtype=torch.float32)
    r_scalar = torch.randn(1, dtype=torch.float32)
    x = x_scalar.expand(128)
    r = r_scalar.expand(128)
    out = fused_silu_residual(x, r)
    ref = reference(x, r)
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)
    assert out.unique().numel() == 1


def test_three_dimensional_strided():
    x = torch.randn(2, 5, 17)
    r = torch.randn(2, 5, 17)
    x = make_noncontiguous(x)
    r = make_noncontiguous(r)
    out = fused_silu_residual(x, r)
    torch.testing.assert_close(out, reference(x, r), atol=1e-6, rtol=1e-6)


def test_gradcheck_float32():
    # Autograd's strict numerical gradient check. The kernel exposes a
    # float64 instantiation so the finite-difference Jacobian is meaningful.
    x32 = torch.randn(3, 7, dtype=torch.float64, requires_grad=True)
    r32 = torch.randn(3, 7, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b: fused_silu_residual(a, b), (x32, r32)
    )


def test_strict_float32_tolerance():
    # Large contiguous tensor through the vectorized path, held to the exact
    # acceptance bound with both atol and rtol at 1e-6.
    torch.manual_seed(7)
    for scale in (0.5, 2.0, 8.0):
        x = torch.randn(1 << 18, dtype=torch.float32) * scale
        r = torch.randn(1 << 18, dtype=torch.float32)
        out = fused_silu_residual(x, r)
        torch.testing.assert_close(out, reference(x, r), atol=1e-6, rtol=1e-6)
        dy = torch.randn_like(x)
        gx, gr = torch.autograd.grad(
            fused_silu_residual(x.requires_grad_(), r.requires_grad_()),
            (x, r), grad_outputs=dy)
        ref_gx, _ = reference_backward(x, dy)
        torch.testing.assert_close(gx, ref_gx, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(gr, dy, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
