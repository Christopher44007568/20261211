"""Small deterministic classifier used by the end-to-end acceptance workload."""

from __future__ import annotations

from dataclasses import dataclass

from ._runtime import ensure_torch

torch = ensure_torch()


@dataclass(frozen=True)
class ModelSpec:
    input_dim: int = 16
    hidden_dim: int = 32
    num_classes: int = 4
    dtype: str = "float64"
    init_seed: int = 20261211

    @property
    def torch_dtype(self):
        return getattr(torch, self.dtype)

    def validate(self) -> None:
        if self.input_dim < 1 or self.hidden_dim < 1 or self.num_classes < 2:
            raise ValueError("model dimensions must be positive and classes at least two")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError(f"unsupported deterministic dtype: {self.dtype}")


def build_model(spec: ModelSpec):
    spec.validate()
    torch.manual_seed(int(spec.init_seed))
    return torch.nn.Sequential(
        torch.nn.Linear(spec.input_dim, spec.hidden_dim, dtype=spec.torch_dtype),
        torch.nn.Tanh(),
        torch.nn.Linear(spec.hidden_dim, spec.num_classes, dtype=spec.torch_dtype),
    )


def initial_model_state(spec: ModelSpec) -> dict[str, torch.Tensor]:
    model = build_model(spec)
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def state_flat(state: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([tensor.detach().cpu().reshape(-1) for tensor in state.values()])


def make_dataset(
    sample_count: int,
    spec: ModelSpec,
    *,
    seed: int = 20261211,
    input_scale: float = 0.45,
):
    """Create a fixed learnable dataset with input margin for an L-infinity ball."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    teacher_weight = (
        torch.randn(
            spec.input_dim,
            spec.num_classes,
            generator=generator,
            dtype=spec.torch_dtype,
        )
        * 0.35
    )
    teacher_bias = torch.randn(spec.num_classes, generator=generator, dtype=spec.torch_dtype) * 0.08
    x = input_scale * torch.randn(
        sample_count,
        spec.input_dim,
        generator=generator,
        dtype=spec.torch_dtype,
    )
    y = (x @ teacher_weight + teacher_bias).argmax(dim=1).to(torch.long)
    return x.contiguous(), y.contiguous()
