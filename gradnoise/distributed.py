"""Real multi-process workers coordinated by a parameter-server parent.

The in-process :class:`~gradnoise.engine.ParameterServer` proves determinism
independently of thread/process scheduling; this module adds genuine OS
processes over :mod:`multiprocessing` queues. Each worker owns a
counter-based Gaussian stream and, on (re)start, resumes strictly above the
durable ledger high-water mark. A reconnect after a simulated worker crash
therefore cannot replay any previously injected noise.
"""

from __future__ import annotations

import multiprocessing as mp

from .engine import ParameterServer
from .ledger import NoiseLedger
from .model import LinearModel, SyntheticData, mini_batch_gradient
from .noise import NoiseInjector
from .prng import GaussianStream


def worker_loop(spec: dict, request_queue, reply_queue) -> None:
    """Entry point executed inside each spawned worker process."""
    data = SyntheticData(
        num_samples=spec["num_samples"],
        dimension=spec["feature_dimension"],
        seed=spec["data_seed"],
        label_noise=spec["label_noise"],
    )
    model = LinearModel(data.dimension, [0.0] * data.dimension)
    indices = data.shard(spec["worker_id"], spec["num_workers"])
    counter = int(spec["start_counter"])

    while True:
        message = request_queue.get()
        if message["command"] == "stop":
            reply_queue.put(
                {"worker_id": spec["worker_id"], "event": "stopped"}
            )
            return
        if message["command"] != "compute":
            raise ValueError("unknown command %r" % message["command"])
        model.weights = list(message["weights"])
        stream = GaussianStream(
            seed=spec["seed"],
            stream_id=spec["worker_id"],
            block_size=spec["block_size"],
            counter=counter,
        )
        injector = NoiseInjector(
            stream, spec["noise_sigma"], chunk_size=spec["chunk_size"]
        )
        gradient = mini_batch_gradient(model, data, indices)
        injector.inject(gradient)
        counter_after = stream.counter
        reply_queue.put(
            {
                "worker_id": spec["worker_id"],
                "event": "gradient",
                "gradient": gradient,
                "counter_before": counter,
                "counter_after": counter_after,
            }
        )
        counter = counter_after


class DistributedCluster:
    """Spawn one OS process per worker and drive synchronous rounds."""

    def __init__(
        self,
        data: SyntheticData,
        num_workers: int,
        seed: int,
        ledger: NoiseLedger,
        learning_rate: float = 0.05,
        noise_sigma: float = 0.01,
        block_size: int = 4096,
        chunk_size: int = 4096,
        start_method: str = "spawn",
    ) -> None:
        self.data = data
        self.num_workers = num_workers
        self.seed = seed
        self.ledger = ledger
        self.learning_rate = learning_rate
        self.noise_sigma = noise_sigma
        self.block_size = min(block_size, max(1, data.dimension // 10))
        self.chunk_size = min(chunk_size, self.block_size)
        self._ctx = mp.get_context(start_method)
        self._reply_queue = self._ctx.Queue()
        self._request_queues: dict[int, mp.Queue] = {}
        self._processes: dict[int, object] = {}
        self.model = LinearModel(data.dimension, [0.0] * data.dimension)
        self.round_index = 0
        self.trajectory: list[list[float]] = [list(self.model.weights)]

    def _spec(self, worker_id: int, start_counter: int) -> dict:
        return {
            "worker_id": worker_id,
            "num_workers": self.num_workers,
            "seed": self.seed,
            "data_seed": self.data._seed,
            "num_samples": self.data._num_samples,
            "feature_dimension": self.data._feature_dimension,
            "label_noise": self.data._label_noise,
            "block_size": self.block_size,
            "chunk_size": self.chunk_size,
            "start_counter": start_counter,
            "noise_sigma": self.noise_sigma,
        }

    def start_worker(self, worker_id: int) -> None:
        """(Re)start a worker resuming strictly above its consumed noise."""
        counter = self.ledger.high_water(worker_id)
        request_queue = self._ctx.Queue()
        process = self._ctx.Process(
            target=worker_loop,
            args=(self._spec(worker_id, counter), request_queue, self._reply_queue),
            name="gradnoise-worker-%d" % worker_id,
        )
        process.daemon = True
        process.start()
        self._request_queues[worker_id] = request_queue
        self._processes[worker_id] = process

    def start_all(self) -> None:
        for worker_id in range(self.num_workers):
            self.start_worker(worker_id)

    def run_round(self) -> list[float]:
        for worker_id in range(self.num_workers):
            self._request_queues[worker_id].put(
                {"command": "compute", "weights": list(self.model.weights)}
            )
        replies = {}
        while len(replies) < self.num_workers:
            reply = self._reply_queue.get()
            replies[reply["worker_id"]] = reply
        aggregate = [0.0] * self.model.dimension
        for worker_id in range(self.num_workers):
            reply = replies[worker_id]
            if reply["counter_after"] <= reply["counter_before"]:
                raise RuntimeError("worker %d did not advance its stream" % worker_id)
            self.ledger.consume(worker_id, reply["counter_after"])
            for coordinate, value in enumerate(reply["gradient"]):
                aggregate[coordinate] += value
        for coordinate in range(self.model.dimension):
            self.model.weights[coordinate] -= (
                self.learning_rate * aggregate[coordinate] / self.num_workers
            )
        self.round_index += 1
        self.trajectory.append(list(self.model.weights))
        return list(self.model.weights)

    def run(self, rounds: int) -> list[list[float]]:
        for _ in range(rounds):
            self.run_round()
        return list(self.trajectory)

    def simulate_reconnect(self, worker_id: int) -> None:
        """Kill a worker process and restart it without replaying noise."""
        process = self._processes.pop(worker_id)
        process.terminate()
        process.join(timeout=10)
        self._request_queues.pop(worker_id)
        self.start_worker(worker_id)

    def shutdown(self) -> None:
        for queue in self._request_queues.values():
            queue.put({"command": "stop"})
        for process in self._processes.values():
            process.join(timeout=10)
        self._request_queues.clear()
        self._processes.clear()

    def as_in_process_equivalent(self) -> ParameterServer:
        """Return the in-process server with identical configuration."""
        return ParameterServer(
            self.data,
            self.num_workers,
            seed=self.seed,
            learning_rate=self.learning_rate,
            noise_sigma=self.noise_sigma,
            block_size=self.block_size,
            chunk_size=self.chunk_size,
        )
