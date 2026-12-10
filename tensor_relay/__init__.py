"""Intermediate-tensor relay for distributed training simulations."""

from .codec import (
    CodecPayload,
    decode_float32,
    encode_float32,
)
from .metrics import (
    compare_numeric,
    max_relative_error,
    relative_l2_error,
    scaled_max_absolute_error,
)
from .protocol import (
    AckLost,
    ChecksumError,
    FrameLost,
    LinkDisconnected,
    TensorFrame,
    make_message_id,
)
from .recovery import (
    DeliveryRecord,
    IdempotentReceiver,
    RecoveryLedger,
    ReceivedTensor,
)
from .transport import (
    FaultInjectingLink,
    PacedLink,
    build_frame,
    deliver_with_retry,
)

__all__ = [
    "AckLost",
    "ChecksumError",
    "CodecPayload",
    "DeliveryRecord",
    "FaultInjectingLink",
    "FrameLost",
    "IdempotentReceiver",
    "LinkDisconnected",
    "PacedLink",
    "ReceivedTensor",
    "RecoveryLedger",
    "TensorFrame",
    "build_frame",
    "compare_numeric",
    "decode_float32",
    "deliver_with_retry",
    "encode_float32",
    "make_message_id",
    "max_relative_error",
    "relative_l2_error",
    "scaled_max_absolute_error",
]

__version__ = "1.0.0"
