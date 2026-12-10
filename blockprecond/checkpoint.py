"""Atomic checkpoint and resume helpers."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .layout import BlockLayout


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def save_optimizer_checkpoint(
    directory: str | Path,
    *,
    parameters: np.ndarray,
    packed: np.ndarray | None,
    layout: BlockLayout,
    step: int,
    schedule: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {"parameters": np.asarray(parameters, dtype=np.float64)}
    if packed is not None:
        arrays["packed"] = np.asarray(packed, dtype=np.float64)
    np.savez_compressed(directory / "state.npz", **arrays)
    payload = {
        "format": "blockprecond-checkpoint-v1",
        "step": int(step),
        "layout": layout.to_dict(),
        "schedule": schedule or {},
        "extra": extra or {},
        "has_packed": packed is not None,
    }
    _atomic_write_json(directory / "checkpoint.json", payload)
    return directory / "checkpoint.json"


def load_optimizer_checkpoint(directory: str | Path) -> dict[str, Any]:
    directory = Path(directory)
    metadata_path = directory / "checkpoint.json"
    state_path = directory / "state.npz"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    state = np.load(state_path)
    layout = BlockLayout.from_dict(metadata["layout"])
    parameters = state["parameters"]
    if parameters.shape != (layout.n_params,):
        raise ValueError("checkpoint parameter shape does not match layout")
    packed = state["packed"] if "packed" in state.files else None
    if packed is not None and packed.shape != (layout.num_blocks, 3):
        raise ValueError("checkpoint packed shape does not match layout")
    return {"metadata": metadata, "layout": layout, "parameters": parameters, "packed": packed}
