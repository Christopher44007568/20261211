"""Identity-preserving shard execution and canonical result aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch
from torch import nn

from .core import GradientPenaltyResult, gradient_penalty
from .interpolation import DEFAULT_SEED, canonical_alpha, make_shards, validate_partition
from .precision import resolve_compute_dtype


@dataclass
class WorkerShardResult:
    """A worker's local result, still labeled by global sample ids."""

    rank: int
    sample_ids: torch.Tensor
    penalty_contribution: torch.Tensor
    input_gradients: torch.Tensor
    parameter_gradients: list[torch.Tensor]
    interpolation: torch.Tensor
    alpha: torch.Tensor
    gradient_norms: torch.Tensor
    penalty_terms: torch.Tensor


def _worker_process_initializer() -> None:
    # Each process worker has one physical compute stream.  The parent uses
    # vectorized torch threads for the in-process fast path.
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass


def compute_worker_shard(
    critic: Any,
    real_shard: Optional[torch.Tensor] = None,
    fake_shard: Optional[torch.Tensor] = None,
    points_shard: Optional[torch.Tensor] = None,
    alpha_shard: Optional[torch.Tensor] = None,
    sample_ids: Optional[torch.Tensor] = None,
    global_batch_size: Optional[int] = None,
    rank: int = 0,
    **options: Any,
) -> WorkerShardResult:
    """Compute one shard with the global batch denominator.

    The returned tensors are indexed in the shard's local order.  The
    accompanying ``sample_ids`` map every local row back to its canonical
    global identity.
    """

    result = gradient_penalty(
        critic,
        real_shard,
        fake_shard,
        points=points_shard,
        alpha=alpha_shard,
        seed=None,
        normalization_batch_size=global_batch_size,
        **options,
    )
    if sample_ids is None:
        sample_ids = torch.arange(result.input_gradients.shape[0], dtype=torch.long)
    return WorkerShardResult(
        rank=int(rank),
        sample_ids=sample_ids.detach().cpu().to(torch.long),
        penalty_contribution=result.penalty.detach(),
        input_gradients=result.input_gradients.detach(),
        parameter_gradients=[gradient.detach() for gradient in result.parameter_gradients],
        interpolation=result.interpolation.detach(),
        alpha=result.alpha.detach(),
        gradient_norms=result.gradient_norms.detach(),
        penalty_terms=result.penalty_terms.detach(),
    )


def _run_worker_task(task: tuple[Any, ...]) -> WorkerShardResult:
    (
        rank,
        critic,
        real_shard,
        fake_shard,
        points_shard,
        alpha_shard,
        sample_ids,
        global_batch_size,
        options,
    ) = task
    return compute_worker_shard(
        critic,
        real_shard,
        fake_shard,
        points_shard,
        alpha_shard,
        sample_ids,
        global_batch_size,
        rank,
        **options,
    )


def run_worker_gradient_penalty(
    critic: Any,
    real: Optional[torch.Tensor] = None,
    fake: Optional[torch.Tensor] = None,
    points: Optional[torch.Tensor] = None,
    *,
    workers: int = 2,
    mode: str = "contiguous",
    backend: str = "sequential",
    seed: Optional[int] = DEFAULT_SEED,
    alpha: Optional[torch.Tensor] = None,
    **options: Any,
) -> GradientPenaltyResult:
    """Run gradient penalty over deterministic worker shards and merge by id.

    ``backend="sequential"`` executes logical shards in the parent process.
    ``backend="process"`` uses a fork-based process pool.  ``backend="thread"``
    uses a thread pool for callable models that release the GIL.

    Worker outputs are never concatenated in completion order.  Every row is
    placed at its canonical global sample id before reduction.
    """

    if points is None and fake is None and isinstance(real, torch.Tensor):
        points = real
        real = None

    if points is not None:
        batch_size = int(points.shape[0])
        input_device = points.device
    else:
        if real is None or fake is None:
            raise ValueError("provide either (real, fake) or points")
        batch_size = int(real.shape[0])
        input_device = real.device

    parameters = options.pop("parameters", None)
    if parameters is None and isinstance(critic, nn.Module):
        parameters = list(critic.parameters())
    elif parameters is not None:
        parameters = list(parameters)
    else:
        parameters = []
    # Worker aggregation returns explicit merged gradients.  Writing local
    # .grad inside each shard would make sequential shards overwrite each other.
    options.pop("populate_gradients", None)

    precision = options.get("precision", "auto")
    compute_dtype = resolve_compute_dtype(
        parameters,
        precision,
        points.dtype if points is not None else real.dtype,
    )
    coefficient = float(options.get("coefficient", 1.0))
    target = float(options.get("target", 1.0))
    chunk_size = options.get("chunk_size", "auto")

    if alpha is None:
        canonical_alpha_tensor = canonical_alpha(
            batch_size,
            seed,
            compute_dtype,
            input_device,
        )
    else:
        canonical_alpha_tensor = alpha.to(
            dtype=compute_dtype,
            device=input_device,
        ).reshape(batch_size)

    shards = make_shards(batch_size, workers, mode)
    validate_partition(shards, batch_size)

    if batch_size == 0:
        empty_result = gradient_penalty(
            critic,
            real,
            fake,
            points=points,
            alpha=canonical_alpha_tensor,
            seed=None,
            **options,
        )
        empty_result.worker_reports = []
        return empty_result

    tasks: list[tuple[Any, ...]] = []
    for shard in shards:
        indices = shard.indices.to(device=input_device)
        real_shard = real[indices] if real is not None else None
        fake_shard = fake[indices] if fake is not None else None
        points_shard = points[indices] if points is not None else None
        alpha_shard = canonical_alpha_tensor[indices]
        task_options = dict(options)
        task_options["parameters"] = parameters
        tasks.append(
            (
                shard.rank,
                critic,
                real_shard,
                fake_shard,
                points_shard,
                alpha_shard,
                shard.indices,
                batch_size,
                task_options,
            )
        )

    if backend == "sequential":
        reports = [_run_worker_task(task) for task in tasks]
    elif backend == "process":
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        context = mp.get_context("fork")
        with ProcessPoolExecutor(
            max_workers=min(len(shards), max(1, int(workers))),
            mp_context=context,
            initializer=_worker_process_initializer,
        ) as executor:
            reports = list(executor.map(_run_worker_task, tasks))
    elif backend == "thread":
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
            reports = list(executor.map(_run_worker_task, tasks))
    else:
        raise ValueError(f"unknown worker backend: {backend!r}")

    reported_ids = torch.cat([report.sample_ids for report in reports], dim=0)
    expected_ids = torch.arange(batch_size, dtype=torch.long)
    if torch.sort(reported_ids).values.tolist() != expected_ids.tolist():
        raise RuntimeError("worker interpolation sample identity partition is invalid")

    first_report = reports[0]
    merged_input_gradients = torch.zeros(
        (batch_size, *first_report.input_gradients.shape[1:]),
        dtype=first_report.input_gradients.dtype,
        device=first_report.input_gradients.device,
    )
    merged_interpolation = torch.zeros(
        (batch_size, *first_report.interpolation.shape[1:]),
        dtype=first_report.interpolation.dtype,
        device=first_report.interpolation.device,
    )
    merged_norms = torch.zeros(
        (batch_size,),
        dtype=first_report.gradient_norms.dtype,
        device=first_report.gradient_norms.device,
    )
    merged_terms = torch.zeros(
        (batch_size,),
        dtype=first_report.penalty_terms.dtype,
        device=first_report.penalty_terms.device,
    )
    merged_parameter_gradients = [
        torch.zeros_like(gradient) for gradient in first_report.parameter_gradients
    ]
    penalty_parts: list[torch.Tensor] = []

    for report in reports:
        ids = report.sample_ids.to(device=merged_input_gradients.device).long()
        merged_input_gradients[ids] = report.input_gradients.to(
            device=merged_input_gradients.device
        )
        merged_interpolation[ids] = report.interpolation.to(
            device=merged_interpolation.device
        )
        merged_norms[ids] = report.gradient_norms.to(device=merged_norms.device)
        merged_terms[ids] = report.penalty_terms.to(device=merged_terms.device)
        for accumulator, gradient in zip(
            merged_parameter_gradients,
            report.parameter_gradients,
        ):
            accumulator.add_(gradient.to(device=accumulator.device))
        penalty_parts.append(report.penalty_contribution.to(device=merged_input_gradients.device))

    penalty = torch.stack(penalty_parts).sum().detach()
    return GradientPenaltyResult(
        penalty=penalty,
        input_gradients=merged_input_gradients,
        parameter_gradients=merged_parameter_gradients,
        interpolation=merged_interpolation,
        alpha=canonical_alpha_tensor,
        sample_ids=expected_ids,
        gradient_norms=merged_norms,
        penalty_terms=merged_terms,
        coefficient=coefficient,
        target=target,
        compute_dtype=compute_dtype,
        chunk_size=int(chunk_size) if isinstance(chunk_size, int) else 32,
        worker_reports=reports,
    )
