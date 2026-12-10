"""Cross-worker gradient encoding and long-horizon error control.

The package is intentionally standard-library only.  Its canonical training
loop compares a compressed worker chain against a lossless float64 chain on
the same deterministic gradient sequence.
"""

from .benchmark import BenchmarkConfig, run_benchmark
from .cluster import ProcessClusterResult, run_process_cluster
from .framing import Frame, FrameError, encode_frame, decode_frame
from .nodes import (
    CorruptOnceLink,
    DropOnceLink,
    InMemoryLink,
    NodeGuard,
    NodeReport,
    send_reliable,
)
from .quant import BlockCodecError, decode_vector, encode_vector
from .scenario import GradientScenario, shard_bounds
from .session import CodecPacket, CodecSession, SmallValueLedger
from .trainer import LongHorizonConfig, run_long_horizon

__version__ = "0.1.0"

__all__ = [
    "BenchmarkConfig",
    "BlockCodecError",
    "ProcessClusterResult",
    "run_process_cluster",
    "CodecPacket",
    "CodecSession",
    "Frame",
    "FrameError",
    "GradientScenario",
    "LongHorizonConfig",
    "NodeGuard",
    "NodeReport",
    "CorruptOnceLink",
    "DropOnceLink",
    "InMemoryLink",
    "send_reliable",
    "SmallValueLedger",
    "decode_frame",
    "decode_vector",
    "encode_frame",
    "encode_vector",
    "run_benchmark",
    "run_long_horizon",
    "shard_bounds",
]
