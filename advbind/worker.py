"""Top-level worker task executed by persistent OS worker processes."""

from __future__ import annotations

import resource
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .identity import deterministic_signs
from .model import ModelSpec, build_model


@dataclass
class ShardTask:
    task_id: str
    step: int
    rank: int
    worker_count: int
    plan_id: str
    seed: int
    epsilon: float
    microbatch_size: int
    algorithm: str
    spec: ModelSpec
    model_state: dict[str, torch.Tensor]
    sample_ids: np.ndarray
    x: torch.Tensor
    y: torch.Tensor
    delta: torch.Tensor | None = None
    generate_next_delta: bool = True
    record_clean_loss: bool = True


@dataclass
class ShardResult:
    task_id: str
    step: int
    rank: int
    plan_id: str
    worker_pid: int
    sample_ids: np.ndarray
    clean_losses: torch.Tensor
    training_losses: torch.Tensor
    used_delta: torch.Tensor | None
    next_delta: torch.Tensor | None
    used_max_abs: torch.Tensor | None
    used_l2: torch.Tensor | None
    next_max_abs: torch.Tensor | None
    next_l2: torch.Tensor | None
    gradients: list[torch.Tensor]
    clean_loss_sum: float
    training_loss_sum: float
    microbatch_count: int
    peak_rss_kib: int
    cuda_peak_bytes: int | None
    worker_threads: int


_WORKER_MODEL: torch.nn.Module | None = None
_WORKER_MODEL_SPEC_KEY: tuple[Any, ...] | None = None
_THREAD_LOCAL = threading.local()
_CLEAN_EXECUTOR: ThreadPoolExecutor | None = None


def _clean_forward_losses(
    model: torch.nn.Module,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        clean_logits = model(x_batch)
        return F.cross_entropy(clean_logits, y_batch, reduction="none").detach().cpu()


def _clean_loss_executor() -> ThreadPoolExecutor:
    global _CLEAN_EXECUTOR
    if _CLEAN_EXECUTOR is None:
        _CLEAN_EXECUTOR = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="advbind-clean-forward",
        )
    return _CLEAN_EXECUTOR


def _get_worker_model(spec: ModelSpec, state: dict[str, torch.Tensor]) -> torch.nn.Module:
    """Reuse one model object per process or thread lane and reload state."""
    spec_key = (
        spec.input_dim,
        spec.hidden_dim,
        spec.num_classes,
        spec.dtype,
        spec.init_seed,
    )
    model = getattr(_THREAD_LOCAL, "model", None)
    model_key = getattr(_THREAD_LOCAL, "spec_key", None)
    if model is None or model_key != spec_key:
        model = build_model(spec)
        _THREAD_LOCAL.model = model
        _THREAD_LOCAL.spec_key = spec_key
    model.load_state_dict(state)
    model.to(dtype=spec.torch_dtype)
    return model


def worker_initializer() -> None:
    """Give each execution unit one deterministic CPU compute lane."""
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Inter-op threads can only be configured once in a process.
        pass
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        # Some CPU kernels do not have a deterministic implementation; the
        # float64 workload used by this project is deterministic with one thread.
        pass


def _row_norms(delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flattened = delta.detach().reshape(delta.shape[0], -1)
    return flattened.abs().amax(dim=1).cpu(), torch.linalg.vector_norm(flattened, dim=1).cpu()


def _generate_delta_from_gradient(
    gradient_x: torch.Tensor,
    sample_ids: np.ndarray,
    *,
    seed: int,
    step: int,
    epsilon: float,
) -> torch.Tensor:
    gradient_sign = torch.sign(gradient_x)
    if not bool((gradient_sign == 0).any()):
        return (float(epsilon) * gradient_sign).detach().cpu()

    # Exact-zero gradients receive a deterministic per-sample/per-feature sign
    # from the identity counter stream.  This branch is rare in the float64
    # synthetic workload and keeps every perturbation at full L-infinity scale.
    tie_signs_np = deterministic_signs(
        seed=seed,
        generation_step=step,
        sample_ids=sample_ids,
        dim=gradient_x.shape[1],
        domain=2,
    )
    tie_signs = torch.from_numpy(tie_signs_np).to(dtype=gradient_x.dtype, device=gradient_x.device)
    direction = torch.where(
        gradient_x != 0,
        gradient_sign,
        tie_signs,
    )
    return (float(epsilon) * direction).detach().cpu()


def run_shard_task(task: ShardTask) -> ShardResult:
    """Execute one deterministic sample shard and return identity-labeled outputs."""
    worker_initializer()
    if task.algorithm not in {"normal", "reuse_fgsm", "same_step_fgsm"}:
        raise ValueError(f"unknown algorithm: {task.algorithm}")
    if task.epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    if task.microbatch_size <= 0:
        raise ValueError("microbatch_size must be positive")

    sample_ids = np.asarray(task.sample_ids, dtype=np.int64).reshape(-1)
    sample_count = int(sample_ids.shape[0])
    if task.x.shape[0] != sample_count or task.y.shape[0] != sample_count:
        raise ValueError("sample ids, x and y lengths must match")
    if task.delta is not None and task.delta.shape != task.x.shape:
        raise ValueError("delta shape must match x shape")

    model = _get_worker_model(task.spec, task.model_state)
    model.train()
    # Workers and distributed ranks are long-lived.  Loading a fresh parameter
    # state must not leave the previous task's accumulated gradients in place.
    model.zero_grad(set_to_none=True)

    clean_parts: list[torch.Tensor] = []
    training_parts: list[torch.Tensor] = []
    used_delta_parts: list[torch.Tensor] = []
    next_delta_parts: list[torch.Tensor] = []
    used_max_parts: list[torch.Tensor] = []
    used_l2_parts: list[torch.Tensor] = []
    next_max_parts: list[torch.Tensor] = []
    next_l2_parts: list[torch.Tensor] = []

    clean_loss_sum = 0.0
    training_loss_sum = 0.0
    microbatch_count = 0
    dtype = task.spec.torch_dtype

    if sample_count == 0:
        gradients = [torch.zeros_like(parameter.detach().cpu()) for parameter in model.parameters()]
        clean_losses = torch.empty(0, dtype=torch.float64)
        training_losses = torch.empty(0, dtype=torch.float64)
        used_delta = (
            torch.empty((0, task.spec.input_dim), dtype=dtype)
            if task.delta is not None
            else None
        )
        next_delta = torch.empty((0, task.spec.input_dim), dtype=dtype) if task.generate_next_delta else None
        return ShardResult(
            task_id=task.task_id,
            step=task.step,
            rank=task.rank,
            plan_id=task.plan_id,
            worker_pid=os_getpid(),
            sample_ids=sample_ids,
            clean_losses=clean_losses,
            training_losses=training_losses,
            used_delta=used_delta,
            next_delta=next_delta,
            used_max_abs=torch.empty(0, dtype=torch.float64),
            used_l2=torch.empty(0, dtype=torch.float64),
            next_max_abs=torch.empty(0, dtype=torch.float64),
            next_l2=torch.empty(0, dtype=torch.float64),
            gradients=gradients,
            clean_loss_sum=0.0,
            training_loss_sum=0.0,
            microbatch_count=0,
            peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            cuda_peak_bytes=int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
            worker_threads=int(torch.get_num_threads()),
        )

    for start in range(0, sample_count, task.microbatch_size):
        end = min(start + task.microbatch_size, sample_count)
        local_ids = sample_ids[start:end]
        x_batch = task.x[start:end].to(dtype=dtype)
        y_batch = task.y[start:end].to(dtype=torch.long)
        microbatch_count += 1

        if task.algorithm == "normal":
            logits = model(x_batch)
            clean_losses = F.cross_entropy(logits, y_batch, reduction="none")
            loss_sum = F.cross_entropy(logits, y_batch, reduction="sum")
            loss_sum.backward()
            clean_parts.append(clean_losses.detach().cpu().to(torch.float64))
            training_parts.append(clean_losses.detach().cpu().to(torch.float64))
            clean_loss_sum += float(loss_sum.detach().item())
            training_loss_sum += float(loss_sum.detach().item())
            continue

        if task.algorithm == "reuse_fgsm":
            assert task.delta is not None, "reuse_fgsm requires the bound delta package"
            delta_batch = task.delta[start:end].detach().to(dtype=dtype)
            used_delta_parts.append(delta_batch.cpu())
            max_abs, l2 = _row_norms(delta_batch)
            used_max_parts.append(max_abs)
            used_l2_parts.append(l2)

            clean_future = None
            if task.record_clean_loss:
                # The required clean-sample loss is an extra no-gradient forward.
                # Run it concurrently with the longer adversarial path; model
                # parameters are read-only during both forwards.
                clean_future = _clean_loss_executor().submit(
                    _clean_forward_losses,
                    model,
                    x_batch,
                    y_batch,
                )

            adversarial_input = (x_batch + delta_batch).detach().requires_grad_(True)
            adversarial_logits = model(adversarial_input)
            adversarial_losses = F.cross_entropy(adversarial_logits, y_batch, reduction="none")
            adversarial_loss_sum = adversarial_losses.sum()
            adversarial_loss_sum.backward()
            training_parts.append(adversarial_losses.detach().cpu().to(torch.float64))
            training_loss_sum += float(adversarial_loss_sum.detach().item())

            if task.generate_next_delta:
                if adversarial_input.grad is None:
                    raise RuntimeError("adversarial input gradient was not produced")
                next_delta_batch = _generate_delta_from_gradient(
                    adversarial_input.grad.detach(),
                    local_ids,
                    seed=task.seed,
                    step=task.step,
                    epsilon=task.epsilon,
                )
                next_delta_parts.append(next_delta_batch)
                next_max, next_l2 = _row_norms(next_delta_batch)
                next_max_parts.append(next_max)
                next_l2_parts.append(next_l2)

            if clean_future is not None:
                clean_losses = clean_future.result().to(torch.float64)
                clean_parts.append(clean_losses)
                clean_loss_sum += float(clean_losses.sum().item())
            else:
                clean_parts.append(torch.zeros(end - start, dtype=torch.float64))
            continue

        # strict same-step FGSM: clean gradient creates the perturbation used
        # by the adversarial forward/backward in this same microbatch.
        clean_input = x_batch.detach().clone().requires_grad_(True)
        clean_logits = model(clean_input)
        clean_losses = F.cross_entropy(clean_logits, y_batch, reduction="none")
        clean_loss_sum_value = clean_losses.sum()
        input_gradient = torch.autograd.grad(
            clean_loss_sum_value,
            clean_input,
            retain_graph=False,
        )[0]
        clean_parts.append(clean_losses.detach().cpu().to(torch.float64))
        clean_loss_sum += float(clean_loss_sum_value.detach().item())

        delta_batch = _generate_delta_from_gradient(
            input_gradient.detach(),
            local_ids,
            seed=task.seed,
            step=task.step,
            epsilon=task.epsilon,
        ).to(dtype=dtype)
        used_delta_parts.append(delta_batch.cpu())
        max_abs, l2 = _row_norms(delta_batch)
        used_max_parts.append(max_abs)
        used_l2_parts.append(l2)

        adversarial_input = (x_batch + delta_batch).detach()
        adversarial_logits = model(adversarial_input)
        adversarial_losses = F.cross_entropy(adversarial_logits, y_batch, reduction="none")
        adversarial_loss_sum = adversarial_losses.sum()
        adversarial_loss_sum.backward()
        training_parts.append(adversarial_losses.detach().cpu().to(torch.float64))
        training_loss_sum += float(adversarial_loss_sum.detach().item())

    clean_losses = torch.cat(clean_parts, dim=0)
    training_losses = torch.cat(training_parts, dim=0)
    used_delta = torch.cat(used_delta_parts, dim=0).cpu() if used_delta_parts else None
    next_delta = torch.cat(next_delta_parts, dim=0).cpu() if next_delta_parts else None
    used_max_abs = torch.cat(used_max_parts, dim=0).cpu() if used_max_parts else None
    used_l2 = torch.cat(used_l2_parts, dim=0).cpu() if used_l2_parts else None
    next_max_abs = torch.cat(next_max_parts, dim=0).cpu() if next_max_parts else None
    next_l2 = torch.cat(next_l2_parts, dim=0).cpu() if next_l2_parts else None

    gradients = []
    for parameter in model.parameters():
        gradient = parameter.grad
        if gradient is None:
            gradient = torch.zeros_like(parameter)
        gradients.append(gradient.detach().cpu().clone())

    return ShardResult(
        task_id=task.task_id,
        step=task.step,
        rank=task.rank,
        plan_id=task.plan_id,
        worker_pid=os_getpid(),
        sample_ids=sample_ids,
        clean_losses=clean_losses,
        training_losses=training_losses,
        used_delta=used_delta,
        next_delta=next_delta,
        used_max_abs=used_max_abs,
        used_l2=used_l2,
        next_max_abs=next_max_abs,
        next_l2=next_l2,
        gradients=gradients,
        clean_loss_sum=clean_loss_sum,
        training_loss_sum=training_loss_sum,
        microbatch_count=microbatch_count,
        peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        cuda_peak_bytes=int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
        worker_threads=int(torch.get_num_threads()),
    )


def os_getpid() -> int:
    import os

    return os.getpid()
