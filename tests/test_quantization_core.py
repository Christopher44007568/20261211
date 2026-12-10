import torch
import pytest

import qat_perchannel as qat
from qat_perchannel import native_kernel
from qat_perchannel.quantization import QuantSpec, quantize_per_channel


@pytest.mark.parametrize(
    "channels,width,block",
    [
        (1, 1, 1),
        (1, 13, 3),
        (2, 3, 2),
        (3, 5, 2),
        (7, 13, 3),
        (31, 65, 7),
        (97, 257, 13),
    ],
)
def test_all_backends_match_and_odd_tail_uses_absolute_channel_scale(
    channels, width, block
):
    torch.manual_seed(1000 + channels * 100 + width)
    weight = torch.randn(channels, width, dtype=torch.float32)
    scale = qat.compute_per_channel_scale(weight, QuantSpec())

    reference = quantize_per_channel(
        weight, scale, QuantSpec(), backend="reference"
    )
    blocked = quantize_per_channel(
        weight, scale, QuantSpec(), backend="blocked", channel_block=block
    )

    assert torch.equal(blocked.quantized, reference.quantized)
    assert torch.equal(blocked.dequantized, reference.dequantized)

    if native_kernel.is_available():
        native = quantize_per_channel(
            weight,
            scale,
            QuantSpec(),
            backend="native",
            channel_block=block,
            element_block=5,
        )
        assert torch.equal(native.quantized, reference.quantized)
        assert torch.equal(native.dequantized, reference.dequantized)


def test_explicit_scales_are_not_reused_by_odd_tail_block():
    channels = 7
    width = 5
    weight = torch.ones(channels, width)
    scales = torch.tensor([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])

    for block in (1, 2, 3, 5, 7, 13):
        result = quantize_per_channel(
            weight,
            scales,
            QuantSpec(),
            backend="blocked",
            channel_block=block,
        )
        expected_codes = torch.round(weight / scales[:, None]).clamp(-127, 127)
        expected_dequant = expected_codes * scales[:, None]
        assert torch.equal(result.quantized.float(), expected_codes)
        assert torch.max((result.dequantized - expected_dequant).abs()).item() == 0.0

        # The final odd block contains channels 6 only when block=5 or 7; its
        # output must correspond to scale[6]=1.0, not scale[0]=0.01.
        assert result.quantized[6, 0].item() == 1
        assert result.dequantized[6, 0].item() == pytest.approx(1.0)


def test_zero_scale_channel_is_exact_zero_and_does_not_poison_neighbors():
    weight = torch.tensor(
        [
            [2.0, -3.0, 0.5],
            [100.0, -100.0, 1.0],
            [0.0, 0.0, 0.0],
            [4.0, 5.0, -6.0],
            [7.0, -8.0, 9.0],
        ],
        dtype=torch.float32,
    )
    scale = torch.tensor([0.5, 1.0, 0.0, 1.0, 1.0])
    result = quantize_per_channel(
        weight, scale, QuantSpec(), backend="auto", channel_block=2
    )

    assert torch.isfinite(result.dequantized).all()
    assert result.quantized[2].abs().sum().item() == 0
    assert result.dequantized[2].abs().sum().item() == 0.0

    # Neighboring channels still use their own scales and are not all zero.
    assert result.quantized[1].abs().sum().item() > 0
    assert result.quantized[3].abs().sum().item() > 0


def test_rounding_contract_matches_torch_round_ties_to_even():
    weight = torch.tensor([[0.5, 1.5, 2.5, -0.5, -1.5, -2.5]])
    scale = torch.ones(1)
    result = quantize_per_channel(weight, scale, QuantSpec(), backend="reference")
    expected = torch.tensor([[0, 2, 2, 0, -2, -2]], dtype=torch.int8)
    assert torch.equal(result.quantized, expected)

    half_away = quantize_per_channel(
        weight,
        scale,
        QuantSpec(rounding="half_away"),
        backend="reference",
    )
    expected_away = torch.tensor([[1, 2, 3, -1, -2, -3]], dtype=torch.int8)
    assert torch.equal(half_away.quantized, expected_away)


@pytest.mark.parametrize(
    "bad_scale",
    [
        torch.tensor([1.0, float("nan"), 2.0]),
        torch.tensor([1.0, float("inf"), 2.0]),
        torch.tensor([1.0, -0.1, 2.0]),
        torch.tensor([[1.0, 2.0, 3.0]]),
    ],
)
def test_invalid_scales_raise_instead_of_skipping(bad_scale):
    weight = torch.randn(3, 4)
    with pytest.raises(ValueError):
        quantize_per_channel(weight, bad_scale, QuantSpec(), backend="reference")


def test_multidimensional_conv_weight_uses_output_channel_axis():
    torch.manual_seed(42)
    weight = torch.randn(5, 3, 4, 4)
    scale = qat.compute_per_channel_scale(weight, QuantSpec(channel_dim=0))

    reference = quantize_per_channel(
        weight, scale, QuantSpec(channel_dim=0), backend="reference"
    )
    blocked = quantize_per_channel(
        weight,
        scale,
        QuantSpec(channel_dim=0),
        backend="blocked",
        channel_block=2,
    )
    assert torch.equal(blocked.quantized, reference.quantized)
    assert torch.equal(blocked.dequantized, reference.dequantized)


def test_nonzero_channel_dimension_supported():
    torch.manual_seed(7)
    weight = torch.randn(2, 9, 4)  # [batch, channels, length]
    spec = QuantSpec(channel_dim=1)
    scale = qat.compute_per_channel_scale(weight, spec)
    assert scale.shape == (9,)
    reference = quantize_per_channel(weight, scale, spec, backend="reference")
    blocked = quantize_per_channel(
        weight, scale, spec, backend="blocked", channel_block=4
    )
    assert torch.equal(blocked.quantized, reference.quantized)
    assert torch.equal(blocked.dequantized, reference.dequantized)
