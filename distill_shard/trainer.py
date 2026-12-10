"""Deterministic sharded distillation trainer and checkpoint recovery."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .model import LayerGradients, MomentumSGD, TwoLayerStudent
from .native import NativeKDKernel, load_native_kernel
from .numeric import kd_loss_and_logit_gradient
from .parallel import parallel_native_kd_step
from .shards import TeacherRegistry, normalize_sample_ids


CHECKPOINT_FORMAT = "distill-shard-checkpoint"
CHECKPOINT_VERSION = 1


@dataclass
class BatchResult:
    batch_id: str
    sample_ids: list[str]
    loss: float
    student_logits: np.ndarray
    gradients: LayerGradients
    step: int
    backend: str
    teacher_summary: dict[str, int] = field(default_factory=dict)


class DistillationTrainer:
    def __init__(
        self,
        student: TwoLayerStudent,
        registry: TeacherRegistry | None = None,
        *,
        learning_rate: float = 0.05,
        momentum: float = 0.9,
        temperature: float = 10.0,
        backend: str = "auto",
        native_threads: int = 4,
        native_kernel: NativeKDKernel | None = None,
        parallel_shards: bool = True,
        parallel_workers: int = 12,
    ) -> None:
        if backend not in {"auto", "numpy", "native"}:
            raise ValueError(f"unknown backend {backend!r}")
        self.student = student
        self.registry = registry or TeacherRegistry(student.num_classes)
        if self.registry.num_classes != student.num_classes:
            raise ValueError("registry class count does not match student output dimension")
        self.optimizer = MomentumSGD(student, learning_rate=learning_rate, momentum=momentum)
        self.temperature = float(temperature)
        self.backend_name = backend
        self.native_threads = int(native_threads)
        self.native_kernel = native_kernel
        self.parallel_shards = bool(parallel_shards)
        self.parallel_workers = int(parallel_workers)
        if self.native_kernel is None and backend in {"auto", "native"}:
            self.native_kernel = load_native_kernel(thread_count=self.native_threads)
        if backend == "native" and self.native_kernel is None:
            raise RuntimeError("native backend requested but the fused kernel is unavailable")
        self.step = 0
        self.completed_batches: dict[str, dict[str, Any]] = {}
        self.history: list[dict[str, Any]] = []

    @property
    def active_backend(self) -> str:
        if self.backend_name == "native" or (self.backend_name == "auto" and self.native_kernel is not None):
            return f"native:{self.native_kernel.version}" if self.native_kernel else "native"
        return "numpy-float64"

    def run_batch(
        self,
        batch_id: str,
        sample_ids: list[str],
        x: np.ndarray,
        *,
        temperature: float | None = None,
        apply_optimizer: bool = True,
    ) -> BatchResult:
        if not batch_id or not isinstance(batch_id, str):
            raise ValueError("batch_id must be a non-empty string")
        ids = normalize_sample_ids(sample_ids, name=f"batch {batch_id} sample_ids")
        x_array = np.ascontiguousarray(x, dtype=np.float64)
        if x_array.ndim != 2 or x_array.shape[0] != len(ids):
            raise ValueError(f"x must have one row per sample ID for batch {batch_id}")
        if x_array.shape[1] != self.student.input_dim:
            raise ValueError("x feature dimension does not match the student input layer")
        if batch_id in self.completed_batches:
            raise ValueError(
                f"batch {batch_id!r} was already completed at step "
                f"{self.completed_batches[batch_id]['step']}; use a new batch ID or restore a "
                "checkpoint before the recovery point"
            )

        routed = self.registry.build_routed_teacher(ids)
        teacher_matrix = routed.teacher_matrix
        effective_temperature = self.temperature if temperature is None else float(temperature)

        use_parallel = (
            self.native_kernel is not None
            and self.parallel_shards
            and self.backend_name in {"auto", "native"}
            and len(routed.routes) > 1
        )
        if use_parallel:
            native_output = parallel_native_kd_step(
                self.native_kernel,
                x_array,
                self.student.w1,
                self.student.b1,
                self.student.w2,
                self.student.b2,
                teacher_matrix,
                effective_temperature,
                index_groups=[np.asarray(route.positions, dtype=np.int64) for route in routed.routes],
                max_workers=self.parallel_workers,
            )
            loss = float(native_output["loss"])
            student_logits = native_output["student_logits"]
            gradient_map = native_output["gradients"]
            gradients = LayerGradients(
                w1=gradient_map["w1"],
                b1=gradient_map["b1"],
                w2=gradient_map["w2"],
                b2=gradient_map["b2"],
            )
            backend = native_output["backend"]
        elif self.native_kernel is not None and self.backend_name in {"auto", "native"}:
            native_output = self.native_kernel.step(
                x_array,
                self.student.w1,
                self.student.b1,
                self.student.w2,
                self.student.b2,
                teacher_matrix,
                effective_temperature,
                thread_count=self.native_threads,
            )
            loss = float(native_output["loss"])
            student_logits = native_output["student_logits"]
            gradient_map = native_output["gradients"]
            gradients = LayerGradients(
                w1=gradient_map["w1"],
                b1=gradient_map["b1"],
                w2=gradient_map["w2"],
                b2=gradient_map["b2"],
            )
            backend = native_output["backend"]
        else:
            student_logits = self.student.forward(x_array)
            kd_result = kd_loss_and_logit_gradient(
                student_logits, teacher_matrix, effective_temperature
            )
            gradients = self.student.backward(kd_result.d_student_logits)
            loss = kd_result.loss
            backend = "numpy-float64"

        if apply_optimizer:
            self.optimizer.step(gradients)
            self.step += 1

        record = {
            "batch_id": batch_id,
            "step": self.step,
            "loss": loss,
            "sample_ids": list(ids),
            "temperature": effective_temperature,
            "backend": backend,
            "teacher_summary": self.registry.summary(),
        }
        self.completed_batches[batch_id] = record
        self.history.append(record)
        return BatchResult(
            batch_id=batch_id,
            sample_ids=list(ids),
            loss=loss,
            student_logits=np.asarray(student_logits, dtype=np.float64).copy(),
            gradients=LayerGradients(
                w1=gradients.w1.copy(),
                b1=gradients.b1.copy(),
                w2=gradients.w2.copy(),
                b2=gradients.b2.copy(),
            ),
            step=self.step,
            backend=backend,
            teacher_summary=self.registry.summary(),
        )

    def state_dict(self) -> dict[str, np.ndarray]:
        state = self.student.state_dict()
        state.update(self.optimizer.state_dict())
        return state

    def save_checkpoint(self, directory: str | Path) -> Path:
        checkpoint_dir = Path(directory)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        model_path = checkpoint_dir / "model_and_optimizer.npz"
        model_tmp = checkpoint_dir / "model_and_optimizer.npz.tmp"
        with model_tmp.open("wb") as handle:
            np.savez(handle, **self.state_dict())
        os.replace(model_tmp, model_path)

        registry_path = checkpoint_dir / "teacher_registry.json"
        registry_tmp = checkpoint_dir / "teacher_registry.json.tmp"
        registry_state = self.registry.export_state()
        registry_tmp.write_text(
            json.dumps(registry_state, ensure_ascii=False, sort_keys=True), encoding="utf-8"
        )
        os.replace(registry_tmp, registry_path)

        metadata = {
            "format": CHECKPOINT_FORMAT,
            "version": CHECKPOINT_VERSION,
            "step": self.step,
            "temperature": self.temperature,
            "backend": self.backend_name,
            "native_threads": self.native_threads,
            "parallel_shards": self.parallel_shards,
            "parallel_workers": self.parallel_workers,
            "learning_rate": self.optimizer.learning_rate,
            "momentum": self.optimizer.momentum,
            "model": {
                "input_dim": self.student.input_dim,
                "hidden_dim": self.student.hidden_dim,
                "num_classes": self.student.num_classes,
                "seed": int(self.student.rng.bit_generator.state["state"]["state"]),
            },
            "completed_batches": self.completed_batches,
            "history": self.history,
            "files": {
                "model_and_optimizer.npz": _sha256_file(model_path),
                "teacher_registry.json": _sha256_file(registry_path),
            },
        }
        metadata_path = checkpoint_dir / "checkpoint.json"
        metadata_tmp = checkpoint_dir / "checkpoint.json.tmp"
        metadata_tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(metadata_tmp, metadata_path)
        return checkpoint_dir

    @classmethod
    def load_checkpoint(
        cls,
        directory: str | Path,
        *,
        backend: str = "auto",
        native_threads: int = 4,
    ) -> "DistillationTrainer":
        checkpoint_dir = Path(directory)
        metadata_path = checkpoint_dir / "checkpoint.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"checkpoint metadata not found: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("format") != CHECKPOINT_FORMAT or metadata.get("version") != CHECKPOINT_VERSION:
            raise ValueError("unsupported distillation checkpoint format or version")

        model_path = checkpoint_dir / "model_and_optimizer.npz"
        registry_path = checkpoint_dir / "teacher_registry.json"
        expected_hashes = metadata.get("files", {})
        if _sha256_file(model_path) != expected_hashes.get("model_and_optimizer.npz"):
            raise ValueError("model checkpoint checksum mismatch")
        if _sha256_file(registry_path) != expected_hashes.get("teacher_registry.json"):
            raise ValueError("teacher registry checkpoint checksum mismatch")

        model_config = metadata["model"]
        student = TwoLayerStudent(
            input_dim=int(model_config["input_dim"]),
            hidden_dim=int(model_config["hidden_dim"]),
            num_classes=int(model_config["num_classes"]),
            seed=int(model_config.get("seed", 0)),
        )
        arrays = np.load(model_path, allow_pickle=False)
        student.load_state_dict({name: arrays[name] for name in student.parameter_names()})

        registry_state = json.loads(registry_path.read_text(encoding="utf-8"))
        registry = TeacherRegistry.from_state(registry_state)
        trainer = cls(
            student,
            registry,
            learning_rate=float(metadata.get("learning_rate", 0.05)),
            momentum=float(metadata.get("momentum", 0.9)),
            temperature=float(metadata.get("temperature", 10.0)),
            backend=backend,
            native_threads=native_threads,
            parallel_shards=bool(metadata.get("parallel_shards", True)),
            parallel_workers=int(metadata.get("parallel_workers", 12)),
        )
        trainer.optimizer.load_state_dict(
            {f"velocity_{name}": arrays[f"velocity_{name}"] for name in student.parameter_names()}
        )
        trainer.step = int(metadata.get("step", 0))
        trainer.completed_batches = dict(metadata.get("completed_batches", {}))
        trainer.history = list(metadata.get("history", []))
        return trainer


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
