#!/usr/bin/env python3
"""Small end-to-end example for per-group clipping and parallel workers."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from group_clipper._runtime import ensure_numpy

ensure_numpy()

import numpy as np

from group_clipper import ParamGroup, ProcessActorClipper, SerialGroupClipper


def main() -> None:
    rng = np.random.default_rng(20261211)
    groups = [
        ParamGroup(
            "transformer-attention",
            [rng.normal(size=(128, 64)), rng.normal(size=128)],
            [rng.normal(scale=2.0, size=(128, 64)), rng.normal(scale=2.0, size=128)],
            max_norm=1.0,
            learning_rate=0.01,
        ),
        ParamGroup(
            "embedding",
            [rng.normal(size=(4096, 32))],
            [rng.normal(scale=1e-4, size=(4096, 32))],
            max_norm=10.0,
            learning_rate=0.001,
        ),
        ParamGroup("empty-group", [], [], max_norm=1.0),
    ]

    reference = [
        ParamGroup(g.group_id, [p.copy() for p in g.params], [gr.copy() for gr in g.grads],
                   g.max_norm, g.learning_rate)
        for g in groups
    ]
    serial_records = SerialGroupClipper().step(reference, step=0)

    with ProcessActorClipper(groups, workers=2) as runner:
        parallel_records = runner.step(step=0, return_states=True)

    for serial, parallel in zip(serial_records, parallel_records):
        print(
            f"{serial.group_id}: pre={serial.pre_gradient_norm:.6f} "
            f"post={serial.post_gradient_norm:.6f} coef={serial.clip_coefficient:.6f} "
            f"match={abs(serial.post_gradient_norm - parallel.post_gradient_norm) < 1e-12}"
        )


if __name__ == "__main__":
    main()
