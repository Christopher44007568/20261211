"""Counter-based reproducible gradient noise for distributed parameter updates.

The package is intentionally dependency-free (Python standard library only).

Design pillars:
* Every Gaussian draw is addressed by ``(stream_id, counter)`` through a
 counter-based generator, so wall-clock scheduling, process restarts and
 worker reconnects can never change or replay a noise value.
* Per-worker streams keep independent keys; a persisted high-water counter
 makes replay after reconnect impossible by construction.
* Noise is injected in place into gradient buffers, keeping the extra memory
 bounded to a small chunk plus O(worker) counters.
"""

from .prng import GaussianStream, stream_key
from .noise import NoiseInjector, HeteroscedasticScale
from .ledger import NoiseLedger, LedgerError
from .model import LinearModel, SyntheticData, mini_batch_gradient
from .engine import ParameterServer, WorkerState, Checkpoint, run_noiseless_baseline
from .distributed import DistributedCluster

__all__ = [
    "GaussianStream",
    "stream_key",
    "NoiseInjector",
    "HeteroscedasticScale",
    "NoiseLedger",
    "LedgerError",
    "LinearModel",
    "SyntheticData",
    "mini_batch_gradient",
    "ParameterServer",
    "WorkerState",
    "Checkpoint",
    "run_noiseless_baseline",
    "DistributedCluster",
]
