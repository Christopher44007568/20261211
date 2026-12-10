"""Atomic QAT checkpoints with scale-drift detection."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch

from ._bootstrap import ensure_torch_importable

ensure_torch_importable()


CHECKPOINT_FORMAT = "qat-perchannel-checkpoint/1"


class CheckpointError(RuntimeError):
    pass


class ScaleDriftError(CheckpointError):
    """Raised when restored scale tensors do not match the checkpoint manifest."""


@dataclass
class ScaleAudit:
    ok: bool
    path: Optional[Path] = None
    step: Optional[int] = None
    mismatches: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    fingerprints: Dict[str, str] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class CheckpointState:
    path: Path
    step: int
    cursor: Optional[int]
    config: Dict[str, Any]
    audit: ScaleAudit
    extra: Dict[str, Any] = field(default_factory=dict)


def scale_fingerprint(scale: torch.Tensor) -> str:
    """Return a stable SHA-256 fingerprint of a scale tensor's raw bytes."""

    tensor = scale.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("utf-8"))
    digest.update(str(tuple(tensor.shape)).encode("utf-8"))

    try:
        raw = bytes(tensor.untyped_storage())
    except Exception:
        raw = tensor.numpy().tobytes()
    digest.update(raw)
    return digest.hexdigest()


def collect_scale_tensors(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    scales: Dict[str, torch.Tensor] = {}
    for name, tensor in model.named_parameters():
        if name == "scale" or name.endswith(".scale") or name.endswith("_scale"):
            scales[name] = tensor
    for name, tensor in model.named_buffers():
        if name == "scale" or name.endswith(".scale") or name.endswith("_scale"):
            scales[name] = tensor
    return scales


def build_scale_manifest(model: torch.nn.Module) -> Dict[str, Dict[str, Any]]:
    manifest: Dict[str, Dict[str, Any]] = {}
    for name, tensor in collect_scale_tensors(model).items():
        manifest[name] = {
            "fingerprint": scale_fingerprint(tensor),
            "shape": list(tuple(tensor.shape)),
            "dtype": str(tensor.dtype),
        }
    return manifest


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-{os.getpid()}-", dir=path.parent
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _atomic_json_write(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)


def save_checkpoint(
    path: os.PathLike[str] | str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    *,
    step: int,
    config: Mapping[str, Any],
    cursor: Optional[int] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Save model, optional optimizer, deterministic RNG state, and scale hashes."""

    checkpoint_path = Path(path)
    scale_manifest = build_scale_manifest(model)

    rng_state: Dict[str, Any] = {
        "torch_cpu": torch.random.get_rng_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        rng_state["torch_cuda"] = torch.cuda.get_rng_state_all()

    try:
        import numpy as np

        rng_state["numpy"] = np.random.get_state()
    except ImportError:
        pass

    payload: Dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "step": int(step),
        "cursor": None if cursor is None else int(cursor),
        "config": dict(config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "rng_state": rng_state,
        "scale_manifest": scale_manifest,
        "extra": dict(extra or {}),
    }
    _atomic_torch_save(payload, checkpoint_path)

    manifest_path = checkpoint_path.with_suffix(".json")
    _atomic_json_write(
        {
            "format": CHECKPOINT_FORMAT,
            "step": int(step),
            "cursor": payload["cursor"],
            "config": dict(config),
            "scale_manifest": scale_manifest,
            "extra": dict(extra or {}),
        },
        manifest_path,
    )
    return scale_manifest


def _load_payload(path: Path) -> Dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def audit_payload(payload: Mapping[str, Any], path: Optional[Path] = None) -> ScaleAudit:
    expected_manifest = payload.get("scale_manifest")
    if not isinstance(expected_manifest, Mapping):
        return ScaleAudit(
            ok=False,
            path=path,
            step=payload.get("step"),
            error="checkpoint does not contain a scale manifest",
        )

    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, Mapping):
        return ScaleAudit(ok=False, path=path, error="checkpoint has no model_state_dict")

    mismatches: Dict[str, Dict[str, Any]] = {}
    actual_fingerprints: Dict[str, str] = {}
    for name, expected in expected_manifest.items():
        if name not in state_dict:
            mismatches[name] = {"reason": "missing_scale", "expected": expected}
            continue
        tensor = state_dict[name]
        actual = scale_fingerprint(tensor)
        actual_fingerprints[name] = actual
        if actual != expected.get("fingerprint"):
            mismatches[name] = {
                "reason": "fingerprint_mismatch",
                "expected_fingerprint": expected.get("fingerprint"),
                "actual_fingerprint": actual,
                "expected_shape": expected.get("shape"),
                "actual_shape": list(tuple(tensor.shape)),
            }

    return ScaleAudit(
        ok=not mismatches,
        path=path,
        step=payload.get("step"),
        mismatches=mismatches,
        fingerprints=actual_fingerprints,
    )


def audit_checkpoint(path: os.PathLike[str] | str) -> ScaleAudit:
    checkpoint_path = Path(path)
    try:
        payload = _load_payload(checkpoint_path)
    except Exception as error:  # corrupted or unreadable checkpoint
        return ScaleAudit(ok=False, path=checkpoint_path, error=f"{type(error).__name__}: {error}")
    return audit_payload(payload, checkpoint_path)


def _restore_rng_state(rng_state: Mapping[str, Any]) -> None:
    if "torch_cpu" in rng_state:
        torch.random.set_rng_state(rng_state["torch_cpu"])
    if "python" in rng_state:
        random.setstate(rng_state["python"])
    if "torch_cuda" in rng_state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
    if "numpy" in rng_state:
        try:
            import numpy as np

            np.random.set_state(rng_state["numpy"])
        except ImportError:
            pass


def load_checkpoint(
    path: os.PathLike[str] | str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    *,
    verify_scale: bool = True,
    load_rng: bool = True,
    strict: bool = True,
) -> CheckpointState:
    checkpoint_path = Path(path)
    payload = _load_payload(checkpoint_path)
    audit = audit_payload(payload, checkpoint_path)
    if verify_scale and not audit.ok:
        raise ScaleDriftError(
            f"scale drift detected while restoring {checkpoint_path}: "
            f"{sorted(audit.mismatches)}"
        )

    model.load_state_dict(payload["model_state_dict"], strict=strict)
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if load_rng:
        _restore_rng_state(payload.get("rng_state", {}))

    return CheckpointState(
        path=checkpoint_path,
        step=int(payload["step"]),
        cursor=payload.get("cursor"),
        config=dict(payload.get("config", {})),
        audit=audit,
        extra=dict(payload.get("extra", {})),
    )


def scale_drift_void_report(audit: ScaleAudit) -> Dict[str, Any]:
    """Machine-readable contract used by acceptance reports."""

    return {
        "scale_drift_detected": not audit.ok,
        "metrics_valid": audit.ok,
        "all_metrics_void": not audit.ok,
        "mismatches": audit.mismatches,
        "error": audit.error,
    }
