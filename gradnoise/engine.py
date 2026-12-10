"""Synchronous distributed parameter server with reproducible noise updates.

Each round every worker computes a deterministic mini-batch gradient at the
current weights, injects one independent counter-based Gaussian stream, and
the server aggregates worker gradients in a fixed worker-id order before a
single SGD step. Aggregation order and stream addressing are independent of
process scheduling, so restarting or reconnecting workers cannot change a
trajectory.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable

from .ledger import LedgerError, NoiseLedger
from .model import LinearModel, SyntheticData, mini_batch_gradient
from .noise import HeteroscedasticScale, NoiseInjector
from .prng import GaussianStream


def _atomic_write_json(path: str, payload: dict) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".ckpt-", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


class Checkpoint:
    """JSON-serializable training checkpoint (weights, round and noise state)."""

    def __init__(
        self,
        weights: list[float],
        round_index: int,
        counters: dict[int, int],
        config: dict,
        trajectory: list[list[float]] | None = None,
    ) -> None:
        self.weights = list(weights)
        self.round_index = int(round_index)
        self.counters = {int(k): int(v) for k, v in counters.items()}
        self.config = dict(config)
        self.trajectory = (
            [list(row) for row in trajectory]
            if trajectory is not None
            else [list(self.weights)]
        )

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "round_index": self.round_index,
            "weights": self.weights,
            "counters": {str(k): v for k, v in sorted(self.counters.items())},
            "config": self.config,
            "trajectory": self.trajectory,
        }

    def save(self, path: str) -> None:
        _atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str) -> "Checkpoint":
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls(
            weights=payload["weights"],
            round_index=payload["round_index"],
            counters={int(k): v for k, v in payload["counters"].items()},
            config=payload["config"],
            trajectory=payload.get("trajectory"),
        )


class WorkerState:
    """Runtime handle for one worker's shard, noise stream and injector."""

    def __init__(
        self,
        worker_id: int,
        indices: list[int],
        injector: NoiseInjector,
    ) -> None:
        self.worker_id = worker_id
        self.indices = list(indices)
        self.injector = injector
        self.last_gradient: list[float] | None = None

    @property
    def counter(self) -> int:
        return self.injector.counter


ScaleSpec = (
    float
    | list[float]
    | HeteroscedasticScale
    | Callable[[int, int], float]
    | None
)


class ParameterServer:
    """Deterministic synchronous data-parallel SGD coordinator.

    Parameters
    ----------
    data:
        Shared synthetic data set.
    num_workers:
        Fixed worker count for the run; trajectories are only compared at the
        same worker count.
    seed:
        Global fixed seed; together with worker ids it derives stream keys.
    learning_rate:
        SGD step size applied after fixed-order gradient averaging.
    noise_sigma:
        Default homoscedastic noise standard deviation.
    scale_spec:
        Optional heteroscedastic specification: a vector of length
        ``dimension``, a :class:`HeteroscedasticScale`, or a callable
        ``scale_fn(worker_id, coordinate) -> float`` evaluated lazily.
    ledger_path, checkpoint_path:
        Optional durable locations for the noise ledger and checkpoints.
    block_size, chunk_size:
        Bounds on auxiliary random material.
    """

    def __init__(
        self,
        data: SyntheticData,
        num_workers: int,
        seed: int,
        learning_rate: float = 0.05,
        noise_sigma: float = 0.01,
        scale_spec: ScaleSpec = None,
        ledger_path: str | None = None,
        checkpoint_path: str | None = None,
        block_size: int = 4096,
        chunk_size: int = 4096,
        initial_weights: list[float] | None = None,
    ) -> None:
        if num_workers <= 0:
            raise ValueError("num_workers must be positive")
        if noise_sigma < 0.0:
            raise ValueError("noise_sigma must be non-negative")
        self.data = data
        self.num_workers = int(num_workers)
        self.seed = int(seed)
        self.learning_rate = float(learning_rate)
        self.noise_sigma = float(noise_sigma)
        self.scale_spec = scale_spec
        self.ledger_path = ledger_path
        self.checkpoint_path = checkpoint_path
        # Noise-only memory is at most one block per stream. Use the largest
        # block that keeps block/dimension <= 10%: a large block means each
        # gradient touches only a handful of blocks, avoiding repeated
        # generator re-seeding, while the memory ratio stays provably <= 10%
        # (one float is the per-stream hard floor below dimension ten).
        budget_block = max(1, data.dimension // 10)
        self.block_size = max(1, min(int(block_size), budget_block, data.dimension))
        self.chunk_size = max(
            1, min(int(chunk_size), self.block_size, data.dimension)
        )
        self.model = LinearModel(
            data.dimension,
            initial_weights
            if initial_weights is not None
            else [0.0] * data.dimension,
        )
        self.round_index = 0
        self.trajectory: list[list[float]] = [list(self.model.weights)]
        self.ledger = (
            NoiseLedger.load_or_create(ledger_path)
            if ledger_path
            else NoiseLedger(":memory:")
        )
        self.config = {
            "seed": self.seed,
            "num_workers": self.num_workers,
            "learning_rate": self.learning_rate,
            "noise_sigma": self.noise_sigma,
            "block_size": self.block_size,
            "chunk_size": self.chunk_size,
            "dimension": self.model.dimension,
            "scale_mode": self._scale_mode_name(),
        }
        self.workers = {
            worker_id: self._build_worker(worker_id)
            for worker_id in range(self.num_workers)
        }

    def _scale_mode_name(self) -> str:
        if self.scale_spec is None:
            return "homoscedastic"
        if callable(self.scale_spec):
            return "callable"
        return "vector"

    def _resolve_scale(self, worker_id: int):
        if self.scale_spec is None:
            return self.noise_sigma
        if callable(self.scale_spec):
            spec = self.scale_spec
            return lambda coordinate, wid=worker_id, fn=spec: float(
                fn(wid, coordinate)
            )
        if isinstance(self.scale_spec, HeteroscedasticScale):
            return self.scale_spec
        return HeteroscedasticScale(self.scale_spec)

    def _build_worker(self, worker_id: int, counter: int | None = None) -> WorkerState:
        if counter is None:
            counter = self.ledger.high_water(worker_id)
        stream = GaussianStream(
            seed=self.seed,
            stream_id=worker_id,
            block_size=self.block_size,
            counter=counter,
        )
        injector = NoiseInjector(
            stream=stream,
            scale=self._resolve_scale(worker_id),
            chunk_size=self.chunk_size,
        )
        indices = self.data.shard(worker_id, self.num_workers)
        return WorkerState(worker_id, indices, injector)

    def _worker_gradient(self, worker: WorkerState) -> list[float]:
        gradient = mini_batch_gradient(self.model, self.data, worker.indices)
        start_counter = worker.counter
        # In-place noise over every coordinate; an all-zero gradient still
        # consumes exactly ``dimension`` draws and receives the full noise.
        worker.injector.inject(gradient)
        worker.last_gradient = list(gradient)
        end_counter = worker.counter
        assert end_counter - start_counter == self.model.dimension
        # Durable high-water advance before the update uses this noise.
        self.ledger.consume(worker.worker_id, end_counter)
        return gradient

    def run_round(self) -> list[float]:
        """Execute one synchronous round and return the updated weights."""
        dimension = self.model.dimension
        aggregate = [0.0] * dimension
        # Fixed worker-id order: scheduling interleaving cannot change sums.
        for worker_id in range(self.num_workers):
            gradient = self._worker_gradient(self.workers[worker_id])
            for coordinate in range(dimension):
                aggregate[coordinate] += gradient[coordinate]
        inverse_workers = 1.0 / self.num_workers
        weights = self.model.weights
        for coordinate in range(dimension):
            weights[coordinate] -= (
                self.learning_rate * inverse_workers * aggregate[coordinate]
            )
        self.round_index += 1
        self.trajectory.append(list(self.model.weights))
        self._auto_checkpoint()
        return list(self.model.weights)

    def run(self, rounds: int) -> list[list[float]]:
        for _ in range(rounds):
            self.run_round()
        return list(self.trajectory)

    def _auto_checkpoint(self) -> None:
        if self.checkpoint_path:
            self.save_checkpoint(self.checkpoint_path)

    def save_checkpoint(self, path: str) -> Checkpoint:
        checkpoint = Checkpoint(
            weights=self.model.weights,
            round_index=self.round_index,
            counters=self.ledger.snapshot(),
            config=self.config,
            trajectory=self.trajectory,
        )
        checkpoint.save(path)
        return checkpoint

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        data: SyntheticData,
        scale_spec: ScaleSpec = None,
        ledger_path: str | None = None,
        checkpoint_path: str | None = None,
    ) -> "ParameterServer":
        checkpoint = Checkpoint.load(path)
        config = checkpoint.config
        server = cls(
            data=data,
            num_workers=config["num_workers"],
            seed=config["seed"],
            learning_rate=config["learning_rate"],
            noise_sigma=config["noise_sigma"],
            scale_spec=scale_spec,
            ledger_path=ledger_path,
            checkpoint_path=checkpoint_path,
            block_size=config["block_size"],
            chunk_size=config["chunk_size"],
            initial_weights=checkpoint.weights,
        )
        if server.config["scale_mode"] != config["scale_mode"]:
            raise ValueError("checkpoint scale mode does not match scale_spec")
        # Replay protection: seed every worker strictly at its persisted mark.
        for worker_id, counter in checkpoint.counters.items():
            server.ledger.assert_resumable(worker_id, counter)
            server.workers[worker_id] = server._build_worker(worker_id, counter)
            server.ledger.seed_counter(worker_id, counter)
        server.round_index = checkpoint.round_index
        server.trajectory = [list(row) for row in checkpoint.trajectory]
        return server

    def reconnect_worker(self, worker_id: int) -> WorkerState:
        """Rebuild a worker after disconnect, resuming past all used noise."""
        if not 0 <= worker_id < self.num_workers:
            raise ValueError("unknown worker id %d" % worker_id)
        counter = self.ledger.high_water(worker_id)
        rebuilt = self._build_worker(worker_id, counter)
        # Any attempt to rewind would already have raised inside the ledger;
        # assert additionally that the rebuilt stream cannot replay draws.
        if rebuilt.counter < counter:
            raise LedgerError("reconnect would replay consumed noise")
        self.workers[worker_id] = rebuilt
        return rebuilt

    def auxiliary_memory_floats(self) -> int:
        """Count auxiliary floats held beyond the parameter vector.

        Per worker this is one stream block (the sole random buffer) plus one
        dimension-sized gradient. The gradient is unavoidable working storage
        even on the noiseless path, so the *additional* noise budget counts
        only the block; both views are exposed.
        """
        random_material_per_worker = self.block_size
        gradient_buffer_per_worker = self.model.dimension
        return self.num_workers * (
            random_material_per_worker + gradient_buffer_per_worker
        )

    def additional_noise_memory_floats(self) -> int:
        """Noise-only auxiliary floats (excludes the mandatory gradient)."""
        return self.num_workers * self.block_size

    def noise_memory_ratio(self) -> float:
        """Additional noise memory divided by the parameter count."""
        parameter_count = self.num_workers * self.model.dimension
        return self.additional_noise_memory_floats() / parameter_count


def run_noiseless_baseline(
    data: SyntheticData,
    num_workers: int,
    rounds: int,
    learning_rate: float,
    initial_weights: list[float] | None = None,
) -> list[list[float]]:
    """Reference SGD trajectory with identical aggregation and zero noise."""
    model = LinearModel(
        data.dimension,
        initial_weights if initial_weights is not None else [0.0] * data.dimension,
    )
    shards = [data.shard(worker_id, num_workers) for worker_id in range(num_workers)]
    trajectory = [list(model.weights)]
    for _ in range(rounds):
        aggregate = [0.0] * model.dimension
        for indices in shards:
            gradient = mini_batch_gradient(model, data, indices)
            for coordinate in range(model.dimension):
                aggregate[coordinate] += gradient[coordinate]
        for coordinate in range(model.dimension):
            model.weights[coordinate] -= (
                learning_rate * aggregate[coordinate] / num_workers
            )
        trajectory.append(list(model.weights))
    return trajectory
