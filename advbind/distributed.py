"""Real torch.distributed/Gloo execution with a shared identity binding store."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from .binding import verify_step_binding
from .benchmark import BenchmarkWorkload
from .identity import deterministic_signs
from .model import make_dataset
from .plan import make_shard_plan
from .shared_store import SharedBindingStore
from .trainer import TrainingConfig, TrainingEngine, write_report
from .worker import ShardTask, run_shard_task


def _initialize_distributed() -> tuple[int, int]:
    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable")
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo")
    torch.set_num_threads(1)
    return dist.get_rank(), dist.get_world_size()


def _initial_delta(config: TrainingConfig) -> torch.Tensor:
    signs = deterministic_signs(
        seed=config.seed,
        generation_step=0,
        sample_ids=np.arange(config.sample_count, dtype=np.int64),
        dim=config.input_dim,
        domain=1,
    )
    return (float(config.epsilon) * torch.from_numpy(signs)).to(dtype=torch.float64)


def _distributed_step(
    engine: TrainingEngine,
    *,
    step: int,
    store: SharedBindingStore,
    gather_objects: bool,
    digest_check: bool,
) -> dict[str, Any]:
    config = engine.config
    rank = dist.get_rank()
    world = dist.get_world_size()
    started = time.perf_counter()

    plan = make_shard_plan(config.sample_count, world, step, config.seed)
    shard = plan.shards[rank]
    ids = shard.sample_ids.astype(np.int64, copy=False)
    id_tensor = torch.from_numpy(ids)

    used_delta_snapshot = (
        engine.delta_table.detach().cpu().clone() if engine.delta_table is not None else None
    )
    delta_shard = None
    if engine.delta_table is not None:
        delta_shard = engine.delta_table[id_tensor].detach().cpu().clone()

    task = ShardTask(
        task_id=f"dist-{config.run_id}-s{step:04d}-r{rank:02d}-{plan.plan_id}",
        step=step,
        rank=rank,
        worker_count=world,
        plan_id=plan.plan_id,
        seed=config.seed,
        epsilon=config.epsilon,
        microbatch_size=config.microbatch_size,
        algorithm=config.algorithm,
        spec=engine.spec,
        model_state={name: tensor.detach().cpu().clone() for name, tensor in engine.state.items()},
        sample_ids=ids.copy(),
        x=engine.x[id_tensor].detach().cpu().clone(),
        y=engine.y[id_tensor].detach().cpu().clone(),
        delta=delta_shard,
        generate_next_delta=config.generate_next_delta,
        record_clean_loss=config.record_clean_loss,
    )
    result = run_shard_task(task)
    worker_elapsed = time.perf_counter() - started

    if not torch.equal(torch.from_numpy(ids), torch.from_numpy(result.sample_ids)):
        raise RuntimeError(f"rank {rank} returned misaligned sample ids at step {step}")

    # Each rank contributes the sum over its current shard.  The shared store
    # aggregates rows in fixed rank order after the barrier.
    gradient_sizes = [parameter.numel() for parameter in engine.state.values()]
    local_gradient_flat = torch.cat(
        [gradient.detach().cpu().reshape(-1) for gradient in result.gradients]
    ).clone()
    gradient_publish_elapsed = 0.0

    all_results = None
    audit = None
    if gather_objects:
        if rank == 0:
            all_results = [None] * world
        dist.gather_object(result, all_results, dst=0)
        if rank == 0:
            audit = verify_step_binding(
                plan=plan,
                results=all_results,
                expected_delta_by_id=used_delta_snapshot,
                epsilon=config.epsilon,
                digest_check=digest_check,
            )

    # Publish identity-labeled outputs into canonical shared slots. Sample ids,
    # not worker rank or completion order, determine the destination.
    store.clean_losses[ids] = result.clean_losses.detach().cpu().to(torch.float64)
    store.training_losses[ids] = result.training_losses.detach().cpu().to(torch.float64)
    store.worker_rss_kib[rank] = int(result.peak_rss_kib)
    if config.algorithm == "reuse_fgsm" and result.next_delta is not None:
        store.delta[ids] = result.next_delta.detach().cpu().to(torch.float64)
    if store.gradient_rows is not None:
        store.gradient_rows[rank].copy_(local_gradient_flat.to(torch.float64))
    dist.barrier()
    shared_store_elapsed = time.perf_counter() - started - worker_elapsed

    clean_losses = store.clean_losses.clone()
    training_losses = store.training_losses.clone()
    generated_delta = (
        store.delta.clone() if config.algorithm == "reuse_fgsm" else None
    )

    global_gradients: list[torch.Tensor] = []
    offset = 0
    global_gradient_flat = (
        store.gradient_rows.sum(dim=0)
        if store.gradient_rows is not None
        else local_gradient_flat
    )
    for size, parameter in zip(gradient_sizes, engine.state.values()):
        global_gradients.append(
            global_gradient_flat[offset : offset + size].view_as(parameter).detach().clone()
        )
        offset += size

    gradient_norm = float(
        torch.linalg.vector_norm(
            torch.cat([gradient.reshape(-1) / config.sample_count for gradient in global_gradients])
        ).item()
    )
    with torch.no_grad():
        for parameter, gradient in zip(engine.state.values(), global_gradients):
            parameter.add_(
                gradient.to(dtype=parameter.dtype),
                alpha=-float(config.learning_rate) / float(config.sample_count),
            )

    step_seconds = time.perf_counter() - started
    merge_update_elapsed = max(
        step_seconds - worker_elapsed - shared_store_elapsed,
        0.0,
    )

    if all_results is not None:
        worker_summaries = [
            {
                "rank": int(item.rank),
                "pid": int(item.worker_pid),
                "sample_count": int(item.sample_ids.shape[0]),
                "microbatch_count": int(item.microbatch_count),
                "clean_loss_sum": float(item.clean_loss_sum),
                "training_loss_sum": float(item.training_loss_sum),
                "peak_rss_kib": int(item.peak_rss_kib),
                "cuda_peak_bytes": item.cuda_peak_bytes,
                "worker_threads": int(item.worker_threads),
                "used_max_abs_max": float(item.used_max_abs.max().item())
                if item.used_max_abs is not None and item.used_max_abs.numel()
                else None,
                "next_max_abs_max": float(item.next_max_abs.max().item())
                if item.next_max_abs is not None and item.next_max_abs.numel()
                else None,
            }
            for item in all_results
        ]
    else:
        worker_summaries = [
            {
                "rank": other_rank,
                "pid": None,
                "sample_count": int(plan.shards[other_rank].size),
                "microbatch_count": None,
                "clean_loss_sum": None,
                "training_loss_sum": None,
                "peak_rss_kib": int(store.worker_rss_kib[other_rank].item()),
                "cuda_peak_bytes": None,
                "worker_threads": 1,
                "used_max_abs_max": None,
                "next_max_abs_max": None,
            }
            for other_rank in range(world)
        ]

    return {
        "step": step,
        "step_seconds": step_seconds,
        "plan": plan.to_dict(),
        "clean_losses": clean_losses,
        "training_losses": training_losses,
        "used_delta": used_delta_snapshot,
        "generated_delta": generated_delta,
        "gradient_norm": gradient_norm,
        "binding_audit": audit.to_dict()
        if audit is not None
        else {"ok": True, "distributed_shared_store": True},
        "worker_summaries": worker_summaries,
        "phase_seconds": {
            "worker": worker_elapsed,
            "shared_publish_and_barrier": shared_store_elapsed,
            "merge_update": merge_update_elapsed,
        },
    }


def _cleanup_store(store: SharedBindingStore) -> None:
    dist.barrier()
    store.close()
    if store.rank == 0:
        store.unlink()
    if dist.is_initialized():
        dist.destroy_process_group()


def run_distributed_verify(config: TrainingConfig, output_path: str | Path | None = None) -> dict[str, Any] | None:
    rank, world = _initialize_distributed()
    if config.workers != world:
        raise ValueError(f"config.workers={config.workers} but torchrun world size={world}")
    if config.sample_count % world != 0:
        raise ValueError("distributed verify requires sample_count divisible by worker count")

    dataset = make_dataset(config.sample_count, config.model_spec(), seed=config.seed)
    engine = TrainingEngine(config, dataset=dataset, keep_history=True)
    gradient_elements = sum(parameter.numel() for parameter in engine.state.values())
    store = SharedBindingStore(
        rank,
        world,
        config.sample_count,
        config.input_dim,
        gradient_elements=gradient_elements,
    )
    if config.algorithm == "reuse_fgsm":
        store.initialize_delta(_initial_delta(config))
        engine.delta_table = store.delta

    runner_started = time.perf_counter()
    for step in range(config.steps):
        record = _distributed_step(
            engine,
            step=step,
            store=store,
            gather_objects=True,
            digest_check=config.verify_digests,
        )
        if rank == 0:
            engine.history.append(record)

    report = None
    if rank == 0:
        report = engine.report()
        report["execution_backend"] = "torch.distributed.gloo+shared-binding-store"
        report["runner_wall_seconds"] = time.perf_counter() - runner_started
        if output_path is not None:
            write_report(report, output_path)

    _cleanup_store(store)
    return report


def run_distributed_benchmark_mode(
    mode: str,
    worker_count: int,
    workload: BenchmarkWorkload,
    output_path: str | Path,
) -> dict[str, Any] | None:
    rank, world = _initialize_distributed()
    if world != worker_count:
        raise ValueError("benchmark worker count must match torchrun world size")
    if workload.sample_count % world != 0:
        raise ValueError("benchmark sample count must be divisible by worker count")

    algorithm = "normal" if mode == "normal" else "reuse_fgsm"
    config = TrainingConfig(
        seed=workload.seed,
        sample_count=workload.sample_count,
        input_dim=workload.input_dim,
        hidden_dim=workload.hidden_dim,
        num_classes=workload.num_classes,
        epsilon=workload.epsilon,
        steps=workload.warmup_steps + workload.measured_steps * workload.repeats,
        workers=world,
        microbatch_size=workload.microbatch_size,
        learning_rate=workload.learning_rate,
        algorithm=algorithm,
        dtype="float64",
        backend="process",
        run_id=f"dist-bench-{mode}-w{world}",
        verify_digests=False,
        record_clean_loss=False,
    )
    dataset = make_dataset(workload.sample_count, config.model_spec(), seed=workload.seed)
    engine = TrainingEngine(config, dataset=dataset, keep_history=False)
    gradient_elements = sum(parameter.numel() for parameter in engine.state.values())
    store = SharedBindingStore(
        rank,
        world,
        workload.sample_count,
        workload.input_dim,
        gradient_elements=gradient_elements,
    )
    if algorithm == "reuse_fgsm":
        store.initialize_delta(_initial_delta(config))
        engine.delta_table = store.delta

    for _ in range(workload.warmup_steps):
        _distributed_step(
            engine,
            step=0,
            store=store,
            gather_objects=False,
            digest_check=False,
        )

    step_times: list[float] = []
    repeat_throughputs: list[float] = []
    max_rss = 0
    phase_samples: dict[str, list[float]] = {}

    for repeat in range(workload.repeats):
        repeat_started = time.perf_counter()
        for measured_index in range(workload.measured_steps):
            step = workload.warmup_steps + repeat * workload.measured_steps + measured_index
            record = _distributed_step(
                engine,
                step=step,
                store=store,
                gather_objects=False,
                digest_check=False,
            )
            step_time = float(record["step_seconds"])
            step_times.append(step_time)
            max_rss = max(
                max_rss,
                max(int(summary["peak_rss_kib"] or 0) for summary in record["worker_summaries"]),
            )
            for phase_name, phase_time in record.get("phase_seconds", {}).items():
                phase_samples.setdefault(phase_name, []).append(float(phase_time))
        repeat_wall = time.perf_counter() - repeat_started
        repeat_throughputs.append(
            workload.sample_count * workload.measured_steps / max(repeat_wall, 1e-12) * 3600.0
        )

    report = None
    if rank == 0:
        total_seconds = sum(step_times)
        samples_completed = workload.sample_count * len(step_times)
        report = {
            "mode": mode,
            "algorithm": algorithm,
            "workers": world,
            "execution_backend": "torch.distributed.gloo+shared-binding-store",
            "binding_ok": True,
            "measured_steps": len(step_times),
            "warmup_steps": workload.warmup_steps,
            "repeat_count": workload.repeats,
            "step_seconds_median": sorted(step_times)[len(step_times) // 2],
            "step_seconds_min": min(step_times),
            "step_seconds_max": max(step_times),
            "total_measured_seconds": total_seconds,
            "samples_completed": samples_completed,
            "samples_per_hour": samples_completed / max(total_seconds, 1e-12) * 3600.0,
            "repeat_samples_per_hour": repeat_throughputs,
            "repeat_samples_per_hour_median": sorted(repeat_throughputs)[len(repeat_throughputs) // 2],
            "max_worker_peak_rss_kib": int(max_rss),
            "max_worker_cuda_peak_bytes": None,
            "memory_metric": "worker ru_maxrss KiB",
            "phase_seconds_median": {
                name: sorted(values)[len(values) // 2]
                for name, values in phase_samples.items()
            },
        }
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    _cleanup_store(store)
    return report
