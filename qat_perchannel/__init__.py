"""Deterministic per-channel quantization-aware training toolkit."""

from __future__ import annotations

from ._bootstrap import ensure_torch_importable

ensure_torch_importable()

from .checkpoint import (  # noqa: E402
    CheckpointState,
    ScaleAudit,
    ScaleDriftError,
    audit_checkpoint,
    load_checkpoint,
    save_checkpoint,
    scale_drift_void_report,
)
from .distributed import (  # noqa: E402
    LogicalExecutionUnit,
    partition_from_assignment,
    partition_sample_indices,
    run_partition_equivalence,
)
from .modules import (  # noqa: E402
    PerChannelQuantizer,
    QATMLP,
    QuantizedConv2d,
    QuantizedLinear,
)
from .quantization import (  # noqa: E402
    QuantSpec,
    QuantizationResult,
    compute_per_channel_scale,
    qat_quantize,
    quantize_per_channel,
    scale_gradient,
)

__version__ = "1.0.0"

__all__ = [
    "QuantSpec",
    "QuantizationResult",
    "compute_per_channel_scale",
    "quantize_per_channel",
    "qat_quantize",
    "scale_gradient",
    "PerChannelQuantizer",
    "QuantizedLinear",
    "QuantizedConv2d",
    "QATMLP",
    "partition_sample_indices",
    "partition_from_assignment",
    "LogicalExecutionUnit",
    "run_partition_equivalence",
    "save_checkpoint",
    "load_checkpoint",
    "audit_checkpoint",
    "ScaleAudit",
    "CheckpointState",
    "ScaleDriftError",
    "scale_drift_void_report",
    "__version__",
]
