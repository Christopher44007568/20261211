"""Core gradient-penalty computation and the stepwise reference path."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import torch
from torch import nn

from .interpolation import DEFAULT_SEED, canonical_alpha, make_interpolation
from .precision import promote_parameters, resolve_compute_dtype


@dataclass
class GradientPenaltyResult:
    """All values produced by one gradient-penalty evaluation.

    ``input_gradients`` is the first reverse result,
    ``d critic(z) / d z``.  ``parameter_gradients`` is the second reverse
    result, ``d GP / d theta``, in the order of ``model.parameters()``.
    """

    penalty: torch.Tensor
    input_gradients: torch.Tensor
    parameter_gradients: list[torch.Tensor]
    interpolation: torch.Tensor
    alpha: torch.Tensor
    sample_ids: torch.Tensor
    gradient_norms: torch.Tensor
    penalty_terms: torch.Tensor
    coefficient: float
    target: float
    compute_dtype: torch.dtype
    chunk_size: int
    worker_reports: Optional[list[Any]] = field(default=None)

    def parameter_gradient_map(
        self,
        model: nn.Module,
    ) -> dict[str, torch.Tensor]:
        return {
            name: gradient
            for (name, _), gradient in zip(
                model.named_parameters(),
                self.parameter_gradients,
            )
        }


def _parameter_list(
    critic: Any,
    parameters: Optional[Sequence[nn.Parameter]],
) -> list[nn.Parameter]:
    if parameters is not None:
        return list(parameters)
    if isinstance(critic, nn.Module):
        return list(critic.parameters())
    return []


def _score_vector(scores: torch.Tensor, batch_size: int) -> torch.Tensor:
    if not isinstance(scores, torch.Tensor):
        raise TypeError("critic must return a torch.Tensor")
    if scores.ndim == 1 and scores.shape[0] == batch_size:
        return scores
    if scores.shape == (batch_size, 1):
        return scores.squeeze(1)
    if scores.numel() == batch_size:
        return scores.reshape(batch_size)
    raise ValueError(
        "critic must return one scalar score per sample, with shape "
        f"[{batch_size}] or [{batch_size}, 1], got {tuple(scores.shape)}"
    )


def _resolve_chunk_size(chunk_size: int | str, batch_size: int) -> int:
    if isinstance(chunk_size, str):
        if chunk_size in ("auto", "adaptive"):
            return max(1, min(batch_size, 32))
        if chunk_size in ("all", "full", "batch"):
            return max(1, batch_size)
        raise ValueError(f"unknown chunk_size: {chunk_size!r}")
    value = int(chunk_size)
    if value < 1:
        raise ValueError("chunk_size must be at least one")
    return value


def _empty_result(
    interpolation: torch.Tensor,
    alpha: torch.Tensor,
    parameters: Sequence[nn.Parameter],
    compute_dtype: torch.dtype,
    coefficient: float,
    target: float,
    chunk_size: int,
) -> GradientPenaltyResult:
    batch_size = interpolation.shape[0]
    device = interpolation.device
    return GradientPenaltyResult(
        penalty=torch.zeros((), dtype=compute_dtype, device=device),
        input_gradients=torch.zeros_like(interpolation),
        parameter_gradients=[
            torch.zeros_like(parameter, dtype=compute_dtype, device=parameter.device)
            for parameter in parameters
        ],
        interpolation=interpolation,
        alpha=alpha,
        sample_ids=torch.arange(batch_size, dtype=torch.long, device=device),
        gradient_norms=torch.zeros((0,), dtype=compute_dtype, device=device),
        penalty_terms=torch.zeros((0,), dtype=compute_dtype, device=device),
        coefficient=coefficient,
        target=target,
        compute_dtype=compute_dtype,
        chunk_size=chunk_size,
    )


def _prepare_inputs(
    critic: Any,
    real: Optional[torch.Tensor],
    fake: Optional[torch.Tensor],
    points: Optional[torch.Tensor],
    alpha: Optional[torch.Tensor],
    seed: Optional[int],
    precision: Optional[torch.dtype | str],
    parameters: Optional[Sequence[nn.Parameter]],
    coefficient: float,
    target: float,
    chunk_size: int | str,
    normalization_batch_size: Optional[int],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    int,
    int,
    torch.dtype,
    torch.device,
    list[nn.Parameter],
    int,
]:
    parameters = _parameter_list(critic, parameters)
    input_tensor = points if points is not None else real
    fallback_dtype = input_tensor.dtype if input_tensor is not None else None
    compute_dtype = resolve_compute_dtype(parameters, precision, fallback_dtype)

    if input_tensor is None:
        raise ValueError("provide either (real, fake) or already-interpolated points")
    device = input_tensor.device
    batch_size = int(input_tensor.shape[0])
    resolved_chunk = _resolve_chunk_size(chunk_size, batch_size)
    denominator = (
        int(normalization_batch_size)
        if normalization_batch_size is not None
        else batch_size
    )
    if denominator < 0 or (batch_size > 0 and denominator < 1):
        raise ValueError("normalization_batch_size must be positive for a non-empty batch")

    if points is not None:
        interpolation = points.to(dtype=compute_dtype, device=device).detach()
        resolved_alpha = alpha
        if resolved_alpha is None:
            resolved_alpha = canonical_alpha(batch_size, seed, compute_dtype, device)
        else:
            resolved_alpha = resolved_alpha.to(dtype=compute_dtype, device=device)
        if resolved_alpha.reshape(-1).numel() != batch_size:
            raise ValueError("alpha must contain one coefficient per batch sample")
        resolved_alpha = resolved_alpha.reshape(batch_size)
        return (
            interpolation,
            resolved_alpha,
            batch_size,
            denominator,
            compute_dtype,
            device,
            parameters,
            resolved_chunk,
        )

    if fake is None:
        raise ValueError("fake samples are required when real samples are supplied")
    real_compute = real.to(dtype=compute_dtype, device=device)
    fake_compute = fake.to(dtype=compute_dtype, device=device)
    if alpha is None:
        resolved_alpha = canonical_alpha(batch_size, seed, compute_dtype, device)
    else:
        resolved_alpha = alpha.to(dtype=compute_dtype, device=device).reshape(batch_size)
    interpolation = make_interpolation(real_compute, fake_compute, resolved_alpha)
    return (
        interpolation,
        resolved_alpha,
        batch_size,
        denominator,
        compute_dtype,
        device,
        parameters,
        resolved_chunk,
    )


def gradient_penalty(
    critic: Callable[[torch.Tensor], torch.Tensor] | nn.Module,
    real: Optional[torch.Tensor] = None,
    fake: Optional[torch.Tensor] = None,
    points: Optional[torch.Tensor] = None,
    *,
    interpolated: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    seed: Optional[int] = DEFAULT_SEED,
    coefficient: float = 1.0,
    target: float = 1.0,
    chunk_size: int | str = "auto",
    precision: Optional[torch.dtype | str] = "auto",
    parameters: Optional[Sequence[nn.Parameter]] = None,
    normalization_batch_size: Optional[int] = None,
    populate_gradients: bool = False,
) -> GradientPenaltyResult:
    """Compute the batched/chunked gradient penalty and both reverse results.

    The fast path vectorizes each chunk and releases each higher-order graph
    after its parameter-gradient contribution has been accumulated.  With
    ``chunk_size="auto"`` each chunk contains at most 32 samples.  Set
    ``chunk_size="all"`` for the one-graph full-batch path.
    """

    if points is None and interpolated is not None:
        points = interpolated
    if points is None and fake is None and isinstance(real, torch.Tensor):
        points = real
        real = None

    (
        interpolation,
        resolved_alpha,
        batch_size,
        denominator,
        compute_dtype,
        device,
        parameters,
        resolved_chunk,
    ) = _prepare_inputs(
        critic,
        real,
        fake,
        points,
        alpha,
        seed,
        precision,
        parameters,
        coefficient,
        target,
        chunk_size,
        normalization_batch_size,
    )

    if batch_size == 0:
        result = _empty_result(
            interpolation,
            resolved_alpha,
            parameters,
            compute_dtype,
            coefficient,
            target,
            resolved_chunk,
        )
        if populate_gradients:
            apply_parameter_gradients(parameters, result.parameter_gradients)
        return result

    input_parts: list[torch.Tensor] = []
    norm_parts: list[torch.Tensor] = []
    term_parts: list[torch.Tensor] = []
    parameter_accumulators = [
        torch.zeros_like(parameter, dtype=compute_dtype, device=parameter.device)
        for parameter in parameters
    ]
    term_total = torch.zeros((), dtype=compute_dtype, device=device)

    with promote_parameters(parameters, compute_dtype):
        for start in range(0, batch_size, resolved_chunk):
            end = min(start + resolved_chunk, batch_size)
            chunk_size_actual = end - start
            chunk_points = interpolation[start:end].detach().requires_grad_(True)

            scores = _score_vector(critic(chunk_points), chunk_size_actual)
            input_gradient = torch.autograd.grad(
                scores.sum(),
                chunk_points,
                create_graph=True,
            )[0]
            norms = input_gradient.flatten(start_dim=1).norm(dim=1)
            terms = (norms - target) ** 2

            chunk_loss = coefficient * terms.sum() / denominator
            if parameters:
                chunk_parameter_gradients = torch.autograd.grad(
                    chunk_loss,
                    parameters,
                    allow_unused=True,
                )
                for accumulator, parameter, gradient in zip(
                    parameter_accumulators,
                    parameters,
                    chunk_parameter_gradients,
                ):
                    if gradient is not None:
                        accumulator.add_(gradient.detach())

            term_total = term_total + terms.detach().sum()
            input_parts.append(input_gradient.detach())
            norm_parts.append(norms.detach())
            term_parts.append(terms.detach())

    input_gradients = torch.cat(input_parts, dim=0)
    gradient_norms = torch.cat(norm_parts, dim=0)
    penalty_terms = torch.cat(term_parts, dim=0)
    penalty = (coefficient * term_total / denominator).detach()
    parameter_gradients = [accumulator.detach() for accumulator in parameter_accumulators]

    result = GradientPenaltyResult(
        penalty=penalty,
        input_gradients=input_gradients,
        parameter_gradients=parameter_gradients,
        interpolation=interpolation.detach(),
        alpha=resolved_alpha,
        sample_ids=torch.arange(batch_size, dtype=torch.long, device=device),
        gradient_norms=gradient_norms,
        penalty_terms=penalty_terms,
        coefficient=coefficient,
        target=target,
        compute_dtype=compute_dtype,
        chunk_size=resolved_chunk,
    )
    if populate_gradients:
        apply_parameter_gradients(parameters, parameter_gradients)
    return result


def stepwise_gradient_penalty(
    critic: Callable[[torch.Tensor], torch.Tensor] | nn.Module,
    real: Optional[torch.Tensor] = None,
    fake: Optional[torch.Tensor] = None,
    points: Optional[torch.Tensor] = None,
    *,
    interpolated: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    seed: Optional[int] = DEFAULT_SEED,
    coefficient: float = 1.0,
    target: float = 1.0,
    precision: Optional[torch.dtype | str] = "auto",
    parameters: Optional[Sequence[nn.Parameter]] = None,
    normalization_batch_size: Optional[int] = None,
    populate_gradients: bool = False,
) -> GradientPenaltyResult:
    """Independent per-sample higher-order differentiation reference.

    Each sample gets its own first ``autograd.grad(..., create_graph=True)``
    call.  All per-sample penalty graphs are then combined for one second
    reverse pass over the model parameters.
    """

    if points is None and interpolated is not None:
        points = interpolated
    if points is None and fake is None and isinstance(real, torch.Tensor):
        points = real
        real = None

    (
        interpolation,
        resolved_alpha,
        batch_size,
        denominator,
        compute_dtype,
        device,
        parameters,
        _chunk_size,
    ) = _prepare_inputs(
        critic,
        real,
        fake,
        points,
        alpha,
        seed,
        precision,
        parameters,
        coefficient,
        target,
        1,
        normalization_batch_size,
    )

    if batch_size == 0:
        result = _empty_result(
            interpolation,
            resolved_alpha,
            parameters,
            compute_dtype,
            coefficient,
            target,
            1,
        )
        if populate_gradients:
            apply_parameter_gradients(parameters, result.parameter_gradients)
        return result

    input_parts: list[torch.Tensor] = []
    norm_parts: list[torch.Tensor] = []
    term_graphs: list[torch.Tensor] = []
    term_values: list[torch.Tensor] = []

    with promote_parameters(parameters, compute_dtype):
        for sample_id in range(batch_size):
            sample_points = interpolation[sample_id:sample_id + 1].detach().requires_grad_(True)
            scores = _score_vector(critic(sample_points), 1)
            input_gradient = torch.autograd.grad(
                scores.sum(),
                sample_points,
                create_graph=True,
            )[0]
            norm = input_gradient.flatten(start_dim=1).norm(dim=1).reshape(())
            term = (norm - target) ** 2

            input_parts.append(input_gradient.detach())
            norm_parts.append(norm.detach().reshape(1))
            term_graphs.append(term.reshape(1))
            term_values.append(term.detach().reshape(1))

        penalty_graph = coefficient * torch.cat(term_graphs, dim=0).sum() / denominator
        parameter_gradient_graphs = torch.autograd.grad(
            penalty_graph,
            parameters,
            allow_unused=True,
        ) if parameters else []
        parameter_gradients = [
            gradient.detach()
            if gradient is not None
            else torch.zeros_like(parameter, dtype=compute_dtype, device=parameter.device)
            for parameter, gradient in zip(parameters, parameter_gradient_graphs)
        ]
        penalty = penalty_graph.detach()

    result = GradientPenaltyResult(
        penalty=penalty,
        input_gradients=torch.cat(input_parts, dim=0),
        parameter_gradients=parameter_gradients,
        interpolation=interpolation.detach(),
        alpha=resolved_alpha,
        sample_ids=torch.arange(batch_size, dtype=torch.long, device=device),
        gradient_norms=torch.cat(norm_parts, dim=0),
        penalty_terms=torch.cat(term_values, dim=0),
        coefficient=coefficient,
        target=target,
        compute_dtype=compute_dtype,
        chunk_size=1,
    )
    if populate_gradients:
        apply_parameter_gradients(parameters, parameter_gradients)
    return result


def batched_gradient_penalty(**kwargs: Any) -> GradientPenaltyResult:
    """One-graph full-batch variant of :func:`gradient_penalty`."""

    kwargs["chunk_size"] = "all"
    return gradient_penalty(**kwargs)


def apply_parameter_gradients(
    parameters: Sequence[nn.Parameter],
    gradients: Sequence[torch.Tensor],
    *,
    accumulate: bool = False,
    cast_to_parameter_dtype: bool = True,
) -> None:
    """Write computed GP gradients into ``parameter.grad``."""

    parameters = list(parameters)
    if len(parameters) != len(gradients):
        raise ValueError("parameter and gradient counts differ")
    for parameter, gradient in zip(parameters, gradients):
        value = gradient.detach()
        if cast_to_parameter_dtype and parameter.is_floating_point():
            value = value.to(dtype=parameter.dtype, device=parameter.device)
        if accumulate and parameter.grad is not None:
            parameter.grad.add_(value)
        else:
            parameter.grad = value
