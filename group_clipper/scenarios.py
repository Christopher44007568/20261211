"""Deterministic fixtures covering tiny norms and unequal group sizes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .groups import ParamGroup


RECOVERY_GROUP_SPECS: list[dict[str, Any]] = [
    {
        "group_id": "recovered-a",
        "sizes": [3, 17],
        "max_norm": 0.75,
        "learning_rate": 0.03,
        "gradient_scale_power": -8.0,
    },
    {
        "group_id": "concurrent-b",
        "sizes": [5, 31],
        "max_norm": 2.5,
        "learning_rate": 0.02,
        "gradient_scale_power": 1.5,
    },
    {
        "group_id": "empty-c",
        "sizes": [],
        "max_norm": 1.0,
        "learning_rate": 0.01,
        "gradient_scale_power": 0.0,
    },
]


def build_recovery_fixture(directory: str | Path, seed: int = 20261211, steps: int = 3) -> dict[str, Any]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arrays: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {"seed": seed, "steps": steps, "groups": RECOVERY_GROUP_SPECS}

    for spec in RECOVERY_GROUP_SPECS:
        group_id = spec["group_id"]
        for tensor_index, size in enumerate(spec["sizes"]):
            parameter = rng.normal(0.0, 1.0, size=size).astype(np.float64)
            arrays[f"param__{group_id}__{tensor_index}"] = parameter

        for step in range(steps):
            for tensor_index, size in enumerate(spec["sizes"]):
                power = spec["gradient_scale_power"] + 0.35 * step + 0.11 * tensor_index
                scale = float(10**power)
                gradient = rng.normal(0.0, scale, size=size).astype(np.float64)
                arrays[f"grad_s{step}__{group_id}__{tensor_index}"] = gradient

    np.savez(directory / "fixture.npz", **arrays)
    (directory / "groups.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def load_fixture_arrays(directory: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(directory) / "fixture.npz", allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def build_groups_for_step(
    directory: str | Path,
    arrays: dict[str, np.ndarray],
    step: int,
) -> list[ParamGroup]:
    metadata = json.loads((Path(directory) / "groups.json").read_text(encoding="utf-8"))
    groups: list[ParamGroup] = []
    for spec in metadata["groups"]:
        group_id = spec["group_id"]
        params = [
            arrays[f"param__{group_id}__{index}"].copy()
            for index in range(len(spec["sizes"]))
        ]
        grads = [
            arrays[f"grad_s{step}__{group_id}__{index}"].copy()
            for index in range(len(spec["sizes"]))
        ]
        groups.append(
            ParamGroup(
                group_id=group_id,
                params=params,
                grads=grads,
                max_norm=float(spec["max_norm"]),
                learning_rate=float(spec["learning_rate"]),
            )
        )
    return groups

