"""Minimal WGAN-GP usage example."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gradient_penalty import MLPCritic, gradient_penalty


def main() -> None:
    torch.manual_seed(20261211)
    batch_size = 32
    input_dim = 16
    critic = MLPCritic(input_dim, (64, 64)).double()
    real = torch.randn(batch_size, input_dim, dtype=torch.float64)
    fake = torch.randn(batch_size, input_dim, dtype=torch.float64)

    result = gradient_penalty(
        critic,
        real,
        fake,
        seed=20261211,
        coefficient=10.0,
        target=1.0,
        chunk_size=8,
        precision=torch.float64,
    )

    print(f"penalty={float(result.penalty):.12f}")
    print(f"input gradient shape={tuple(result.input_gradients.shape)}")
    print(
        "parameter gradients="
        f"{[tuple(gradient.shape) for gradient in result.parameter_gradients]}"
    )


if __name__ == "__main__":
    main()
