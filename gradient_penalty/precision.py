"""Precision promotion helpers for half-precision model parameters."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Optional

import torch


def resolve_compute_dtype(
    parameters: Iterable[torch.nn.Parameter],
    requested: Optional[torch.dtype | str],
    fallback: Optional[torch.dtype] = None,
) -> torch.dtype:
    """Return the dtype used for the derivative calculation.

    ``auto`` promotes float16/bfloat16 parameters to float64.  The original
    parameter storage is restored by :func:`promote_parameters`.
    """

    parameters = list(parameters)
    if isinstance(requested, torch.dtype):
        return requested
    if isinstance(requested, str):
        name = requested.lower().replace("torch.", "")
        mapping = {
            "float16": torch.float16,
            "half": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "float": torch.float32,
            "float64": torch.float64,
            "double": torch.float64,
            "native": None,
            "auto": None,
        }
        if name not in mapping:
            raise ValueError(f"unsupported precision: {requested!r}")
        resolved = mapping[name]
        if resolved is not None:
            return resolved
    elif requested is not None:
        raise TypeError(f"unsupported precision dtype: {requested!r}")

    dtypes = {parameter.dtype for parameter in parameters}
    if torch.float64 in dtypes:
        return torch.float64
    if torch.float16 in dtypes or torch.bfloat16 in dtypes:
        return torch.float64
    if torch.float32 in dtypes:
        return torch.float32
    if fallback is not None and fallback.is_floating_point:
        if fallback in (torch.float16, torch.bfloat16):
            return torch.float64
        return fallback
    return torch.float64


@contextmanager
def promote_parameters(
    parameters: Iterable[torch.nn.Parameter],
    compute_dtype: torch.dtype,
):
    """Temporarily cast parameter storage and restore it on exit."""

    parameters = list(parameters)
    originals = [(parameter, parameter.data) for parameter in parameters]
    try:
        for parameter in parameters:
            if parameter.dtype != compute_dtype:
                parameter.data = parameter.data.to(dtype=compute_dtype)
        yield
    finally:
        for parameter, original_data in originals:
            parameter.data = original_data
