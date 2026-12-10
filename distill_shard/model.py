"""Two-layer student MLP and deterministic momentum optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

from .numeric import as_float64


@dataclass(frozen=True)
class LayerGradients:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {"w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2}


class TwoLayerStudent:
    """``x -> Linear(D, H) -> ReLU -> Linear(H, C) -> logits``."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        *,
        seed: int = 20261211,
        w1: np.ndarray | None = None,
        b1: np.ndarray | None = None,
        w2: np.ndarray | None = None,
        b2: np.ndarray | None = None,
    ) -> None:
        if min(input_dim, hidden_dim, num_classes) <= 0:
            raise ValueError("model dimensions must be positive")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.rng = np.random.default_rng(seed)

        if w1 is None:
            limit = np.sqrt(6.0 / (input_dim + hidden_dim))
            self.w1 = self.rng.uniform(-limit, limit, size=(input_dim, hidden_dim))
        else:
            self.w1 = as_float64(w1, "w1")
        if b1 is None:
            self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        else:
            self.b1 = as_float64(b1, "b1")
        if w2 is None:
            limit = np.sqrt(6.0 / (hidden_dim + num_classes))
            self.w2 = self.rng.uniform(-limit, limit, size=(hidden_dim, num_classes))
        else:
            self.w2 = as_float64(w2, "w2")
        if b2 is None:
            self.b2 = np.zeros(num_classes, dtype=np.float64)
        else:
            self.b2 = as_float64(b2, "b2")

        self._validate_shapes()
        self.x: np.ndarray | None = None
        self.pre_activation: np.ndarray | None = None
        self.activation: np.ndarray | None = None
        self.logits: np.ndarray | None = None

    def _validate_shapes(self) -> None:
        expected = {
            "w1": (self.input_dim, self.hidden_dim),
            "b1": (self.hidden_dim,),
            "w2": (self.hidden_dim, self.num_classes),
            "b2": (self.num_classes,),
        }
        actual = {"w1": self.w1.shape, "b1": self.b1.shape, "w2": self.w2.shape, "b2": self.b2.shape}
        if actual != expected:
            raise ValueError(f"parameter shapes mismatch: expected {expected}, got {actual}")

    def parameters(self) -> list[np.ndarray]:
        return [self.w1, self.b1, self.w2, self.b2]

    def parameter_names(self) -> tuple[str, ...]:
        return ("w1", "b1", "w2", "b2")

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "w1": self.w1.copy(),
            "b1": self.b1.copy(),
            "w2": self.w2.copy(),
            "b2": self.b2.copy(),
        }

    def load_state_dict(self, state: Mapping[str, np.ndarray]) -> None:
        self.w1 = as_float64(state["w1"], "w1")
        self.b1 = as_float64(state["b1"], "b1")
        self.w2 = as_float64(state["w2"], "w2")
        self.b2 = as_float64(state["b2"], "b2")
        self._validate_shapes()
        self.clear_cache()

    def clear_cache(self) -> None:
        self.x = None
        self.pre_activation = None
        self.activation = None
        self.logits = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_array = as_float64(x, "x")
        if x_array.ndim != 2 or x_array.shape[1] != self.input_dim:
            raise ValueError(f"x must have shape [N, {self.input_dim}], got {x_array.shape}")

        self.x = x_array
        self.pre_activation = x_array @ self.w1 + self.b1
        self.activation = np.maximum(self.pre_activation, 0.0)
        self.logits = self.activation @ self.w2 + self.b2
        return np.ascontiguousarray(self.logits)

    def backward(self, d_logits: np.ndarray) -> LayerGradients:
        if self.x is None or self.pre_activation is None or self.activation is None:
            raise RuntimeError("backward called before forward")
        gradient_output = as_float64(d_logits, "d_logits")
        if gradient_output.shape != self.logits.shape:
            raise ValueError(
                f"d_logits shape {gradient_output.shape} does not match logits {self.logits.shape}"
            )

        d_w2 = self.activation.T @ gradient_output
        d_b2 = gradient_output.sum(axis=0)
        d_activation = gradient_output @ self.w2.T
        d_pre_activation = d_activation * (self.pre_activation > 0.0)
        d_w1 = self.x.T @ d_pre_activation
        d_b1 = d_pre_activation.sum(axis=0)
        return LayerGradients(
            w1=np.ascontiguousarray(d_w1, dtype=np.float64),
            b1=np.ascontiguousarray(d_b1, dtype=np.float64),
            w2=np.ascontiguousarray(d_w2, dtype=np.float64),
            b2=np.ascontiguousarray(d_b2, dtype=np.float64),
        )


class MomentumSGD:
    """SGD with momentum and per-parameter velocity buffers."""

    def __init__(self, model: TwoLayerStudent, learning_rate: float = 0.05, momentum: float = 0.9):
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        self.model = model
        self.learning_rate = float(learning_rate)
        self.momentum = float(momentum)
        self.velocity = {
            name: np.zeros_like(parameter)
            for name, parameter in zip(model.parameter_names(), model.parameters())
        }

    def step(self, gradients: LayerGradients | Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        gradient_map = gradients.as_dict() if isinstance(gradients, LayerGradients) else dict(gradients)
        updated: dict[str, np.ndarray] = {}
        for name, parameter in zip(self.model.parameter_names(), self.model.parameters()):
            gradient = np.asarray(gradient_map[name], dtype=np.float64)
            velocity = self.velocity[name]
            velocity *= self.momentum
            velocity += gradient
            parameter -= self.learning_rate * velocity
            updated[name] = parameter
        return updated

    def state_dict(self) -> dict[str, np.ndarray]:
        return {f"velocity_{name}": value.copy() for name, value in self.velocity.items()}

    def load_state_dict(self, state: Mapping[str, np.ndarray]) -> None:
        for name in self.model.parameter_names():
            key = f"velocity_{name}"
            if key not in state:
                raise KeyError(f"missing optimizer state {key}")
            self.velocity[name] = as_float64(state[key], key)
