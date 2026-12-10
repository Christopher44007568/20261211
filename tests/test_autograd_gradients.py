import torch
import pytest

import qat_perchannel as qat
from qat_perchannel.quantization import QuantSpec, qat_quantize, scale_gradient


def test_straight_through_weight_gradient_is_unchanged_including_tiny_values():
    torch.manual_seed(11)
    weight = torch.randn(5, 7, dtype=torch.float32, requires_grad=True)
    scale = torch.tensor([0.2, 0.3, 0.0, 0.5, 0.7], requires_grad=True)
    upstream = torch.randn(5, 7, dtype=torch.float32)
    upstream[0, 0] = 1e-12
    upstream[1, 1] = -1e-30
    upstream[2, 2] = 0.0

    result = qat_quantize(weight, scale, QuantSpec(), backend="reference")
    result.dequantized.backward(upstream)

    assert weight.grad is not None
    assert torch.equal(weight.grad, upstream)
    assert torch.isfinite(weight.grad).all()
    assert weight.grad[1, 1].item() == upstream[1, 1].item()


def test_scale_gradient_matches_high_precision_oracle_and_zero_channel():
    torch.manual_seed(12)
    channels, width = 6, 19
    weight = torch.randn(channels, width)
    base_scale = qat.compute_per_channel_scale(weight, QuantSpec())
    base_scale[2] = 0.0
    leaf_scale = base_scale.clone().requires_grad_(True)
    result = qat_quantize(weight, leaf_scale, QuantSpec(), backend="auto")
    upstream = torch.randn(channels, width)
    result.dequantized.backward(upstream)

    q_codes = result.quantized
    expected_fp64 = (upstream.double() * q_codes.double()).sum(dim=1).float()
    assert leaf_scale.grad is not None
    assert torch.isfinite(leaf_scale.grad).all()
    assert torch.max((leaf_scale.grad - expected_fp64).abs()).item() < 1e-6
    assert leaf_scale.grad[2].item() == 0.0

    direct_native_grad = scale_gradient(
        upstream, q_codes, base_scale, QuantSpec(), backend="native"
    )
    assert torch.max((direct_native_grad - expected_fp64).abs()).item() < 1e-6


def test_quantized_linear_backward_has_finite_parameter_gradients():
    torch.manual_seed(13)
    model = qat.QuantizedLinear(8, 5, bias=True, backend="reference")
    x = torch.randn(4, 8)
    target = torch.randn(4, 5)
    loss = torch.nn.functional.mse_loss(model(x), target)
    loss.backward()

    assert model.weight.grad is not None
    assert model.bias.grad is not None
    assert model.quantizer.scale.grad is not None
    assert torch.isfinite(model.weight.grad).all()
    assert torch.isfinite(model.bias.grad).all()
    assert torch.isfinite(model.quantizer.scale.grad).all()
    assert model.weight.grad.shape == model.weight.shape
    assert model.quantizer.scale.grad.shape == model.quantizer.scale.shape


def test_quantized_conv2d_backward_flows_to_weight_and_scale():
    torch.manual_seed(14)
    model = qat.QuantizedConv2d(3, 4, kernel_size=3, padding=1, backend="reference")
    x = torch.randn(2, 3, 8, 8)
    target = torch.randn(2, 4, 8, 8)
    loss = torch.nn.functional.mse_loss(model(x), target)
    loss.backward()

    assert model.conv.weight.grad is not None
    assert model.quantizer.scale.grad is not None
    assert torch.isfinite(model.conv.weight.grad).all()
    assert torch.isfinite(model.quantizer.scale.grad).all()
    assert model.quantizer.scale.grad.shape == (4,)


def test_large_and_tiny_gradients_are_not_filtered():
    torch.manual_seed(15)
    model = qat.QuantizedLinear(6, 4, backend="reference")
    x = torch.randn(3, 6)
    output = model(x)
    upstream = torch.full_like(output, 1e8)
    upstream[0, 0] = 1e-20
    output.backward(upstream)

    weight_grad = model.weight.grad
    assert weight_grad is not None
    assert torch.isfinite(weight_grad).all()
    # STE passes the upstream gradient through the quantizer node unchanged.
    assert weight_grad.abs().max().item() > 1e7
    assert weight_grad.abs().min().item() >= 0.0
