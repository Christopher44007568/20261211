"""Deterministic distributed adversarial training orchestration."""

from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .binding import BindingError, verify_step_binding
from .identity import canonical_float_list, deterministic_signs
from .model import ModelSpec, initial_model_state, make_dataset, state_flat
from .plan import ShardPlan, make_shard_plan, validate_partition
from .worker import ShardResult, ShardTask, run_shard_task, worker_initializer


ALGORITHMS = {"normal", "reuse_fgsm", "same_step_fgsm"}


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 20261211
    sample_count: int = 96
    input_dim: int = 16
    hidden_dim: int = 32
    num_classes: int = 4
    epsilon: float = 0.05
    steps: int = 6
    workers: int = 2
    microbatch_size: int = 32
    learning_rate: float = 0.02
    algorithm: str = "reuse_fgsm"
    dtype: str = "float64"
    backend: str = "process"
    run_id: str = "run"
    generate_next_delta: bool = True
    verify_digests: bool = True
    record_clean_loss: bool = True

    def __post_init__(self) -> None:
        if self.sample_count <= 0:
            raise ValueError("sample_count must be positive")
        if self.steps <= 0:
            raise ValueError("steps must be positive")
        if self.workers < 1:
            raise ValueError("workers must be positive")
        if self.microbatch_size <= 0:
            raise ValueError("microbatch_size must be positive")
        if self.epsilon < 0 or self.learning_rate <= 0:
            raise ValueError("epsilon must be non-negative and learning rate positive")
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"unknown algorithm {self.algorithm!r}")
        if self.backend not in {"process", "thread", "inline"}:
            raise ValueError("backend must be 'process', 'thread', or 'inline'")

    def model_spec(self) -> ModelSpec:
        return ModelSpec(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_classes=self.num_classes,
            dtype=self.dtype,
            init_seed=self.seed + 1009,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InlineWorkerPool:
    worker_count: int

    def __init__(self, worker_count: int) -> None:
        self.worker_count = int(worker_count)

    def map(self, tasks: list[ShardTask]) -> list[ShardResult]:
        return [run_shard_task(task) for task in tasks]

    def close(self) -> None:
        return None


class ThreadWorkerPool:
    """Concurrent in-process execution lanes for CPU PyTorch kernels.

    Each lane uses one PyTorch compute thread.  PyTorch releases the GIL for
    the relevant kernels, and thread-local model caches keep model objects
    disjoint.  Results remain identity-labeled and are merged by the
    coordinator in canonical sample order.
    """

    def __init__(self, worker_count: int) -> None:
        self.worker_count = int(worker_count)
        self.executor = ThreadPoolExecutor(
            max_workers=self.worker_count,
            thread_name_prefix="advbind-worker",
        )

    def map(self, tasks: list[ShardTask]) -> list[ShardResult]:
        return list(self.executor.map(run_shard_task, tasks))

    def close(self) -> None:
        self.executor.shutdown(wait=True)


class ProcessWorkerPool:
    def __init__(self, worker_count: int) -> None:
        self.worker_count = int(worker_count)
        context = mp.get_context("fork")
        self.executor = ProcessPoolExecutor(
            max_workers=self.worker_count,
            mp_context=context,
            initializer=worker_initializer,
        )

    def map(self, tasks: list[ShardTask]) -> list[ShardResult]:
        return list(self.executor.map(run_shard_task, tasks))

    def close(self) -> None:
        self.executor.shutdown(wait=True)


def create_worker_pool(config: TrainingConfig):
    if config.backend == "inline" or config.workers == 1:
        return InlineWorkerPool(config.workers)
    if config.backend == "thread":
        return ThreadWorkerPool(config.workers)
    return ProcessWorkerPool(config.workers)


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


class TrainingEngine:
    """Persistent worker pool plus canonical coordinator aggregation."""

    def __init__(
        self,
        config: TrainingConfig,
        dataset: tuple[torch.Tensor, torch.Tensor] | None = None,
        pool=None,
        keep_history: bool = True,
    ) -> None:
        self.config = config
        self.spec = config.model_spec()
        self.spec.validate()
        torch.set_num_threads(1)

        if dataset is None:
            self.x, self.y = make_dataset(
                config.sample_count,
                self.spec,
                seed=config.seed,
            )
        else:
            self.x, self.y = dataset
            if self.x.shape[0] != config.sample_count:
                raise ValueError("dataset length does not match config.sample_count")

        self.state = initial_model_state(self.spec)
        self.initial_parameters = state_flat(self.state).detach().cpu().clone()

        if config.algorithm == "reuse_fgsm":
            initial_signs = deterministic_signs(
                seed=config.seed,
                generation_step=0,
                sample_ids=np.arange(config.sample_count, dtype=np.int64),
                dim=config.input_dim,
                domain=1,
            )
            self.delta_table: torch.Tensor | None = (
                float(config.epsilon) * torch.from_numpy(initial_signs)
            ).to(dtype=self.spec.torch_dtype)
        else:
            self.delta_table = None

        self.step_index = 0
        self.history: list[dict[str, Any]] = []
        self.keep_history = keep_history
        self._pool = pool
        self._owned_pool = pool is None
        self.pool_started_at = None

    def __enter__(self) -> "TrainingEngine":
        if self._pool is None:
            self.pool_started_at = time.perf_counter()
            self._pool = create_worker_pool(self.config)
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._owned_pool and self._pool is not None:
            self._pool.close()
            self._pool = None

    def _make_tasks(self, plan: ShardPlan) -> list[ShardTask]:
        tasks: list[ShardTask] = []
        for shard in plan.shards:
            ids = shard.sample_ids.astype(np.int64, copy=False)
            id_tensor = torch.from_numpy(ids)
            delta_shard = None
            if self.delta_table is not None:
                delta_shard = self.delta_table[id_tensor].detach().cpu().clone()
            tasks.append(
                ShardTask(
                    task_id=(
                        f"{self.config.run_id}-step{plan.step:04d}-rank{shard.rank:02d}"
                        f"-{plan.plan_id}"
                    ),
                    step=plan.step,
                    rank=shard.rank,
                    worker_count=self.config.workers,
                    plan_id=plan.plan_id,
                    seed=self.config.seed,
                    epsilon=self.config.epsilon,
                    microbatch_size=self.config.microbatch_size,
                    algorithm=self.config.algorithm,
                    spec=self.spec,
                    model_state={
                        name: tensor.detach().cpu().clone()
                        for name, tensor in self.state.items()
                    },
                    sample_ids=ids.copy(),
                    x=self.x[id_tensor].detach().cpu().clone(),
                    y=self.y[id_tensor].detach().cpu().clone(),
                    delta=delta_shard,
                    generate_next_delta=self.config.generate_next_delta,
                    record_clean_loss=self.config.record_clean_loss,
                )
            )
        return tasks

    def _merge_results(
        self,
        plan: ShardPlan,
        results: list[ShardResult],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        dict[str, torch.Tensor],
    ]:
        n = self.config.sample_count
        dtype = self.spec.torch_dtype
        clean_losses = torch.zeros(n, dtype=torch.float64)
        training_losses = torch.zeros(n, dtype=torch.float64)
        used_delta = None
        generated_delta = None
        if any(result.used_delta is not None for result in results):
            used_delta = torch.zeros((n, self.config.input_dim), dtype=dtype)
        if any(result.next_delta is not None for result in results):
            generated_delta = torch.zeros((n, self.config.input_dim), dtype=dtype)

        gradient_sum = {
            name: torch.zeros_like(tensor) for name, tensor in self.state.items()
        }
        state_names = list(self.state.keys())

        for result in results:
            ids = torch.from_numpy(np.asarray(result.sample_ids, dtype=np.int64))
            clean_losses[ids] = result.clean_losses.detach().cpu().to(torch.float64)
            training_losses[ids] = result.training_losses.detach().cpu().to(torch.float64)
            if used_delta is not None and result.used_delta is not None:
                used_delta[ids] = result.used_delta.detach().cpu().to(dtype=dtype)
            if generated_delta is not None and result.next_delta is not None:
                generated_delta[ids] = result.next_delta.detach().cpu().to(dtype=dtype)

            if len(result.gradients) != len(state_names):
                raise RuntimeError(
                    f"worker rank {result.rank} returned {len(result.gradients)} gradients, "
                    f"expected {len(state_names)}"
                )
            for name, gradient in zip(state_names, result.gradients):
                gradient_sum[name].add_(gradient.detach().cpu().to(dtype=dtype))

        return clean_losses, training_losses, used_delta, generated_delta, gradient_sum

    def run_step(self) -> dict[str, Any]:
        if self._pool is None:
            raise RuntimeError("TrainingEngine must be used as a context manager")

        started = time.perf_counter()
        step = self.step_index
        plan = make_shard_plan(
            sample_count=self.config.sample_count,
            worker_count=self.config.workers,
            step=step,
            seed=self.config.seed,
        )
        validate_partition(plan, self.config.sample_count)
        tasks = self._make_tasks(plan)
        results = self._pool.map(tasks)

        audit = verify_step_binding(
            plan=plan,
            results=results,
            expected_delta_by_id=self.delta_table,
            epsilon=self.config.epsilon,
            digest_check=self.config.verify_digests,
        )

        clean_losses, training_losses, used_delta, generated_delta, gradient_sum = (
            self._merge_results(plan, results)
        )

        normalized_gradients = [
            gradient / float(self.config.sample_count)
            for gradient in gradient_sum.values()
        ]
        gradient_norm = float(
            torch.linalg.vector_norm(
                torch.cat([gradient.reshape(-1) for gradient in normalized_gradients])
            ).item()
        )

        with torch.no_grad():
            for name, parameter in self.state.items():
                parameter.add_(
                    gradient_sum[name].to(dtype=parameter.dtype),
                    alpha=-float(self.config.learning_rate)
                    / float(self.config.sample_count),
                )

        if self.config.algorithm == "reuse_fgsm":
            if generated_delta is None:
                raise RuntimeError("reuse_fgsm did not produce next-step perturbations")
            self.delta_table = generated_delta

        step_seconds = time.perf_counter() - started
        worker_summaries = [
            {
                "rank": int(result.rank),
                "pid": int(result.worker_pid),
                "sample_count": int(result.sample_ids.shape[0]),
                "microbatch_count": int(result.microbatch_count),
                "clean_loss_sum": float(result.clean_loss_sum),
                "training_loss_sum": float(result.training_loss_sum),
                "peak_rss_kib": int(result.peak_rss_kib),
                "cuda_peak_bytes": result.cuda_peak_bytes,
                "worker_threads": int(result.worker_threads),
                "used_max_abs_max": float(result.used_max_abs.max().item())
                if result.used_max_abs is not None and result.used_max_abs.numel()
                else None,
                "next_max_abs_max": float(result.next_max_abs.max().item())
                if result.next_max_abs is not None and result.next_max_abs.numel()
                else None,
            }
            for result in results
        ]

        record = {
            "step": step,
            "step_seconds": step_seconds,
            "plan": plan.to_dict(),
            "clean_losses": clean_losses,
            "training_losses": training_losses,
            "used_delta": used_delta,
            "generated_delta": generated_delta,
            "gradient_norm": gradient_norm,
            "binding_audit": audit.to_dict(),
            "worker_summaries": worker_summaries,
        }
        if self.keep_history:
            self.history.append(record)
        self.step_index += 1
        return record

    def report(self) -> dict[str, Any]:
        final_parameters = state_flat(self.state).detach().cpu()
        max_worker_rss = max(
            (
                summary["peak_rss_kib"]
                for step in self.history
                for summary in step["worker_summaries"]
            ),
            default=0,
        )
        max_cuda_bytes = max(
            (
                summary["cuda_peak_bytes"]
                for step in self.history
                for summary in step["worker_summaries"]
                if summary["cuda_peak_bytes"] is not None
            ),
            default=None,
        )
        return {
            "schema": "advbind-training-report-v1",
            "run_id": self.config.run_id,
            "config": self.config.to_dict(),
            "binding_ok": all(step["binding_audit"]["ok"] for step in self.history),
            "initial_parameters": canonical_float_list(self.initial_parameters),
            "final_parameters": canonical_float_list(final_parameters),
            "max_worker_peak_rss_kib": int(max_worker_rss),
            "max_worker_cuda_peak_bytes": max_cuda_bytes,
            "step_count": len(self.history),
            "steps": [
                {
                    "step": step["step"],
                    "step_seconds": step["step_seconds"],
                    "plan_id": step["plan"]["plan_id"],
                    "plan": step["plan"],
                    "clean_losses": canonical_float_list(step["clean_losses"]),
                    "training_losses": canonical_float_list(step["training_losses"]),
                    "used_delta": _jsonable(step["used_delta"]),
                    "generated_delta": _jsonable(step["generated_delta"]),
                    "gradient_norm": step["gradient_norm"],
                    "binding_audit": step["binding_audit"],
                    "worker_summaries": step["worker_summaries"],
                }
                for step in self.history
            ],
        }


def run_training(config: TrainingConfig) -> dict[str, Any]:
    """Run a complete training trajectory with a fresh worker pool."""
    started = time.perf_counter()
    engine = TrainingEngine(config)
    with engine:
        for _ in range(config.steps):
            engine.run_step()
    report = engine.report()
    report["runner_wall_seconds"] = time.perf_counter() - started
    return report


def write_report(report: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        __import__("json").dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return path
