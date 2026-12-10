"""Deterministic split-CNN training checks over 2..8 pipeline nodes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .codec import decode_float32, encode_float32
from .metrics import compare_numeric


WIDTHS = (16, 32, 64, 64, 64, 64, 64, 64)


class ConvBNReLUStage(nn.Module):
    """One pipeline stage: convolution, batch normalization, ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.activation(self.bn(self.conv(features)))


class PipelineCNN(nn.Module):
    """A CNN split into ``world_size`` consecutive pipeline stages."""

    def __init__(self, world_size: int, num_classes: int = 10) -> None:
        super().__init__()
        if not 2 <= world_size <= 8:
            raise ValueError("world_size must be between 2 and 8")
        self.world_size = world_size
        self.widths = WIDTHS[:world_size]
        self.stages = nn.ModuleList(
            [
                ConvBNReLUStage(
                    in_channels=3 if index == 0 else self.widths[index - 1],
                    out_channels=self.widths[index],
                )
                for index in range(world_size)
            ]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(self.widths[-1], num_classes)

    def forward(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        activations: list[torch.Tensor] = []
        features = images
        for stage in self.stages:
            features = stage(features)
            activations.append(features)
        logits = self.classifier(self.pool(features).flatten(1))
        return logits, activations

    def classify(self, final_activation: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(final_activation).flatten(1))


def make_structured_batch(
    *,
    batch_size: int = 4,
    height: int = 16,
    width: int = 16,
    num_classes: int = 10,
    seed: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create deterministic low-frequency images and integer labels."""

    torch.manual_seed(seed)
    y_grid, x_grid = torch.meshgrid(
        torch.linspace(-2.0, 2.0, height),
        torch.linspace(-2.0, 2.0, width),
        indexing="ij",
    )
    images: list[torch.Tensor] = []
    for _ in range(batch_size):
        image = torch.zeros(3, height, width)
        for channel in range(3):
            frequency = int(torch.randint(1, 4, (1,)))
            phase = float(torch.rand(1)) * (2.0 * np.pi)
            image[channel] = (
                torch.sin(frequency * x_grid + phase)
                * torch.cos((frequency + 1) * y_grid + phase)
                + 0.1 * torch.randn(height, width)
            )
        images.append(image)

    labels = torch.randint(0, num_classes, (batch_size,))
    return torch.stack(images), labels


def _relative_loss(reference: float, candidate: float) -> float:
    return abs(candidate - reference) / max(abs(reference), 1e-300)


@dataclass
class NodeNumericReport:
    world_size: int
    batch_seed: int
    tensor_max_relative: float
    loss_max_relative: float
    gradient_max_relative: float
    gradient_scaled_max_absolute: float
    gradient_relative_l2_max: float
    all_hop_loss_relative: float
    exact_roundtrip: bool
    pass_thresholds: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_world_size_numerics(
    world_size: int,
    *,
    batch_size: int = 4,
    spatial_size: int = 16,
    model_seed: int = 20261211,
    tolerance: float = 1e-6,
) -> NodeNumericReport:
    """Compare transmitted tensors, downstream gradients, and loss."""

    torch.manual_seed(model_seed + world_size)
    model = PipelineCNN(world_size)
    model.train()

    images, labels = make_structured_batch(
        batch_size=batch_size,
        height=spatial_size,
        width=spatial_size,
        seed=model_seed + 100_000 + world_size,
    )

    reference_logits, reference_activations = model(images)
    reference_loss = F.cross_entropy(reference_logits, labels)
    boundary_activations = reference_activations[:-1]
    reference_gradients = torch.autograd.grad(
        reference_loss,
        boundary_activations,
        retain_graph=True,
    )
    reference_loss_value = float(reference_loss.detach())

    tensor_errors: list[float] = []
    loss_errors: list[float] = []
    gradient_relative: list[float] = []
    gradient_scaled: list[float] = []
    gradient_l2: list[float] = []
    exact_roundtrip = True

    # End-to-end chain: every boundary is encoded and decoded before the next
    # stage runs.  The codec is lossless, so this should track the reference.
    chained_features = images
    for stage_index, stage in enumerate(model.stages):
        chained_features = stage(chained_features)
        if stage_index < world_size - 1:
            source = chained_features.detach().cpu().contiguous().numpy()
            payload = encode_float32(source, profile="sparse-zlib")
            decoded = decode_float32(payload)
            exact_roundtrip = exact_roundtrip and np.array_equal(
                source.view(np.uint32), decoded.view(np.uint32)
            )
            tensor_metrics = compare_numeric(source, decoded)
            tensor_errors.append(tensor_metrics["max_relative"])
            chained_features = torch.from_numpy(decoded)

    chained_logits = model.classify(chained_features)
    chained_loss = F.cross_entropy(chained_logits, labels)
    all_hop_loss_relative = _relative_loss(
        reference_loss_value, float(chained_loss.detach())
    )
    loss_errors.append(all_hop_loss_relative)

    # Per-boundary target-side derivative check.  Each received tensor is the
    # leaf input to the exact downstream suffix, matching a receiver's local
    # backward pass through the stages hosted after that link.
    for boundary_index, source_tensor in enumerate(boundary_activations):
        source = source_tensor.detach().cpu().contiguous().numpy()
        payload = encode_float32(source, profile="sparse-zlib")
        decoded = decode_float32(payload)
        exact_roundtrip = exact_roundtrip and np.array_equal(
            source.view(np.uint32), decoded.view(np.uint32)
        )
        tensor_metrics = compare_numeric(source, decoded)
        tensor_errors.append(tensor_metrics["max_relative"])

        received = torch.from_numpy(decoded).requires_grad_(True)
        downstream = received
        for stage in model.stages[boundary_index + 1 :]:
            downstream = stage(downstream)

        candidate_logits = model.classify(downstream)
        candidate_loss = F.cross_entropy(candidate_logits, labels)
        candidate_gradient = torch.autograd.grad(candidate_loss, received)[0]

        loss_errors.append(
            _relative_loss(reference_loss_value, float(candidate_loss.detach()))
        )
        gradient_metrics = compare_numeric(
            reference_gradients[boundary_index], candidate_gradient
        )
        gradient_relative.append(gradient_metrics["max_relative"])
        gradient_scaled.append(gradient_metrics["scaled_max_absolute"])
        gradient_l2.append(gradient_metrics["relative_l2"])

    report = NodeNumericReport(
        world_size=world_size,
        batch_seed=model_seed + 100_000 + world_size,
        tensor_max_relative=max(tensor_errors, default=0.0),
        loss_max_relative=max(loss_errors, default=0.0),
        gradient_max_relative=max(gradient_relative, default=0.0),
        gradient_scaled_max_absolute=max(gradient_scaled, default=0.0),
        gradient_relative_l2_max=max(gradient_l2, default=0.0),
        all_hop_loss_relative=all_hop_loss_relative,
        exact_roundtrip=exact_roundtrip,
        pass_thresholds=(
            max(tensor_errors, default=0.0) < tolerance
            and max(loss_errors, default=0.0) < tolerance
            and max(gradient_relative, default=0.0) < tolerance
            and exact_roundtrip
        ),
    )
    return report


def check_abnormal_numeric() -> dict[str, Any]:
    """Check extreme finite magnitudes through codec, loss, and gradient."""

    extreme_values = np.array(
        [
            0.0,
            -0.0,
            1.0e30,
            -1.0e30,
            1.0e-30,
            -1.0e-30,
            np.finfo(np.float32).tiny,
            -np.finfo(np.float32).tiny,
            1.0,
            -1.0,
        ],
        dtype=np.float32,
    ).reshape(2, 5)

    payload = encode_float32(extreme_values, profile="auto")
    decoded = decode_float32(payload)
    exact_bits = np.array_equal(
        extreme_values.view(np.uint32), decoded.view(np.uint32)
    )

    torch.manual_seed(424242)
    layer = nn.Linear(5, 1, bias=True)
    with torch.no_grad():
        layer.weight.copy_(torch.full_like(layer.weight, 1.0e-12))
        layer.bias.zero_()

    target = torch.zeros(2, 1, dtype=torch.float32)
    reference_input = torch.from_numpy(extreme_values).requires_grad_(True)
    reference_loss = F.mse_loss(layer(reference_input), target)
    reference_gradient = torch.autograd.grad(reference_loss, reference_input)[0]

    received_input = torch.from_numpy(decoded).requires_grad_(True)
    candidate_loss = F.mse_loss(layer(received_input), target)
    candidate_gradient = torch.autograd.grad(candidate_loss, received_input)[0]

    loss_relative = _relative_loss(
        float(reference_loss.detach()), float(candidate_loss.detach())
    )
    gradient_metrics = compare_numeric(reference_gradient, candidate_gradient)

    return {
        "exact_bits": bool(exact_bits),
        "payload_format": payload.format_name,
        "payload_ratio": payload.payload_ratio,
        "loss_relative": loss_relative,
        "gradient_max_relative": gradient_metrics["max_relative"],
        "gradient_scaled_max_absolute": gradient_metrics["scaled_max_absolute"],
        "gradient_relative_l2": gradient_metrics["relative_l2"],
        "reference_loss": float(reference_loss.detach()),
        "pass": bool(
            exact_bits
            and loss_relative < 1e-6
            and gradient_metrics["max_relative"] < 1e-6
        ),
    }


def run_payload_matrix(
    world_sizes: range | tuple[int, ...] = range(2, 9),
    *,
    batches: int = 4,
    batch_size: int = 8,
    spatial_size: int = 16,
    seed: int = 20261211,
    profile: str = "sparse-zlib",
) -> dict[str, Any]:
    """Measure lossless compressed payloads on CNN-BN-ReLU-Dropout activations."""

    per_node: list[dict[str, Any]] = []
    total_raw = 0
    total_encoded = 0
    worst_message_ratio = 0.0

    for world_size in world_sizes:
        torch.manual_seed(seed + world_size)
        widths = WIDTHS[:world_size]
        stages = nn.ModuleList(
            [
                ConvBNReLUStage(
                    in_channels=3 if index == 0 else widths[index - 1],
                    out_channels=widths[index],
                )
                for index in range(world_size)
            ]
        )

        node_raw = 0
        node_encoded = 0
        node_worst_ratio = 0.0
        exact_roundtrip = True

        with torch.no_grad():
            for batch_id in range(batches):
                images, _labels = make_structured_batch(
                    batch_size=batch_size,
                    height=spatial_size,
                    width=spatial_size,
                    seed=seed + 50_000 + world_size * 100 + batch_id,
                )
                features = images
                for boundary_index, stage in enumerate(stages[:-1]):
                    features = stage(features)
                    features = F.dropout(features, p=0.5, training=True)
                    tensor = features.detach().cpu().contiguous().numpy()
                    payload = encode_float32(tensor, profile=profile)
                    decoded = decode_float32(payload)
                    exact_roundtrip = exact_roundtrip and np.array_equal(
                        tensor.view(np.uint32), decoded.view(np.uint32)
                    )
                    node_raw += payload.raw_bytes
                    node_encoded += payload.encoded_bytes
                    node_worst_ratio = max(
                        node_worst_ratio, payload.encoded_bytes / payload.raw_bytes
                    )
                    worst_message_ratio = max(
                        worst_message_ratio,
                        payload.encoded_bytes / payload.raw_bytes,
                    )

        node_ratio = node_encoded / node_raw if node_raw else 0.0
        total_raw += node_raw
        total_encoded += node_encoded
        per_node.append(
            {
                "world_size": world_size,
                "boundaries": world_size - 1,
                "batches": batches,
                "raw_bytes": node_raw,
                "encoded_bytes": node_encoded,
                "payload_ratio": node_ratio,
                "payload_reduction": 1.0 - node_ratio,
                "worst_message_ratio": node_worst_ratio,
                "worst_message_reduction": 1.0 - node_worst_ratio,
                "exact_roundtrip": exact_roundtrip,
                "pass": node_ratio <= 0.45 and exact_roundtrip,
            }
        )

    overall_ratio = total_encoded / total_raw if total_raw else 0.0
    return {
        "workload": "Conv-BN-ReLU-Dropout intermediate activations",
        "batches_per_node": batches,
        "batch_shape": [batch_size, 3, spatial_size, spatial_size],
        "per_node": per_node,
        "raw_bytes": total_raw,
        "encoded_bytes": total_encoded,
        "payload_ratio": overall_ratio,
        "payload_reduction": 1.0 - overall_ratio,
        "worst_message_ratio": worst_message_ratio,
        "worst_message_reduction": 1.0 - worst_message_ratio,
        "pass": overall_ratio <= 0.45
        and all(item["pass"] for item in per_node),
    }
