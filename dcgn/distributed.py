"""Distributed node execution, deterministic reduction, and recovery coordinator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from array import array
from typing import Any, Sequence
from pathlib import Path

from .checkpoint import CheckpointStore
from .errors import CheckpointError, TopologyError
from .kernel import PurePythonKernel, get_kernel
from .model import (
    AffineGradients,
    AffineParameters,
    BatchResult,
    FamilyStats,
    GroupPlan,
    ShardSpec,
    topology_fingerprint,
    validate_partition,
)
from .reference import identity_affine


class NodeRuntime:
    """One execution node's local activation and kernel buffers."""

    def __init__(self, shard: ShardSpec, x: array[float], dout: array[float] | None = None):
        self.shard = shard
        self.node_id = shard.node_id
        self.x = x
        self.dout = dout
        self.starts: array[int] | None = None
        self.ends: array[int] | None = None
        self.channel_group: array[int] | None = None

    def bind_plan(self, plan: GroupPlan) -> None:
        self.starts = array("i", [group.start for group in plan.groups])
        self.ends = array("i", [group.end for group in plan.groups])
        self.channel_group = array("i", plan.channel_group_index)

    def compute_stats(self, kernel: Any, plan: GroupPlan) -> list[FamilyStats]:
        if self.starts is None or self.ends is None or self.channel_group is None:
            self.bind_plan(plan)
        assert self.starts is not None and self.ends is not None

        group_count = len(plan.groups)
        local_samples = self.shard.sample_count
        local_spatial = self.shard.spatial_count
        family_count = local_samples * group_count
        counts = array("q", [0]) * family_count
        means = array("d", [0.0]) * family_count
        m2_values = array("d", [0.0]) * family_count

        kernel.local_welford(
            self.x,
            local_samples,
            plan.channels,
            local_spatial,
            self.starts,
            self.ends,
            counts,
            means,
            m2_values,
            1,
        )

        stats: list[FamilyStats] = []
        for local_sample in range(local_samples):
            global_sample = self.shard.sample_start + local_sample
            for group_index, group in enumerate(plan.groups):
                index = local_sample * group_count + group_index
                stats.append(
                    FamilyStats(
                        sample_id=global_sample,
                        group_id=group.group_id,
                        count=int(counts[index]),
                        mean=float(means[index]),
                        m2=float(m2_values[index]),
                    )
                )
        return stats

    def apply_affine(
        self,
        kernel: Any,
        plan: GroupPlan,
        merged_stats: dict[tuple[int, str | int], FamilyStats],
        affine: AffineParameters,
    ) -> AffineGradients | None:
        if self.starts is None or self.ends is None or self.channel_group is None:
            self.bind_plan(plan)
        assert self.channel_group is not None

        group_count = len(plan.groups)
        local_samples = self.shard.sample_count
        local_spatial = self.shard.spatial_count
        family_count = local_samples * group_count
        family_mean = array("d", [0.0]) * family_count
        family_inv_std = array("d", [0.0]) * family_count

        for local_sample in range(local_samples):
            global_sample = self.shard.sample_start + local_sample
            for group_index, group in enumerate(plan.groups):
                stats = merged_stats[(global_sample, group.group_id)]
                index = local_sample * group_count + group_index
                family_mean[index] = stats.mean
                family_inv_std[index] = stats.inverse_std(plan.eps)

        gradients = AffineGradients.zeros(plan.channels) if self.dout is not None else None
        kernel.apply_affine(
            self.x,
            self.dout,
            self.x,  # in-place after statistics have been reduced
            local_samples,
            plan.channels,
            local_spatial,
            group_count,
            self.channel_group,
            family_mean,
            family_inv_std,
            affine.gamma,
            affine.beta,
            gradients.gamma_grad if gradients is not None else None,
            gradients.beta_grad if gradients is not None else None,
            1,
        )
        return gradients


def make_node_from_global(
    shard: ShardSpec,
    global_x: array[float] | Sequence[float],
    plan: GroupPlan,
    spatial_count: int,
    global_dout: array[float] | Sequence[float] | None = None,
) -> NodeRuntime:
    """Copy one rectangular shard out of a complete global activation."""

    channels = plan.channels
    source_x = global_x if isinstance(global_x, array) else array("d", global_x)
    local_length = shard.activation_elements(channels)
    local_x = array("d", [0.0]) * local_length
    local_spatial = shard.spatial_count

    for local_sample in range(shard.sample_count):
        global_sample = shard.sample_start + local_sample
        for channel in range(channels):
            source_start = (
                (global_sample * channels + channel) * spatial_count
                + shard.spatial_start
            )
            local_start = (local_sample * channels + channel) * local_spatial
            slice_length = local_spatial
            local_x[local_start : local_start + slice_length] = source_x[
                source_start : source_start + slice_length
            ]

    local_dout = None
    if global_dout is not None:
        source_dout = global_dout if isinstance(global_dout, array) else array("d", global_dout)
        local_dout = array("d", [0.0]) * local_length
        for local_sample in range(shard.sample_count):
            global_sample = shard.sample_start + local_sample
            for channel in range(channels):
                source_start = (
                    (global_sample * channels + channel) * spatial_count
                    + shard.spatial_start
                )
                local_start = (local_sample * channels + channel) * local_spatial
                slice_length = local_spatial
                local_dout[local_start : local_start + slice_length] = source_dout[
                    source_start : source_start + slice_length
                ]

    return NodeRuntime(shard=shard, x=local_x, dout=local_dout)


def build_nodes(
    shards: Sequence[ShardSpec],
    global_x: array[float] | Sequence[float],
    plan: GroupPlan,
    spatial_count: int,
    global_dout: array[float] | Sequence[float] | None = None,
) -> list[NodeRuntime]:
    return [
        make_node_from_global(shard, global_x, plan, spatial_count, global_dout)
        for shard in shards
    ]


class DistributedGroupNorm:
    """Coordinate a batch across node shards and preserve group identity."""

    def __init__(
        self,
        plan: GroupPlan,
        affine: AffineParameters | None = None,
        kernel: Any | str = "auto",
        store: CheckpointStore | str | Path | None = None,
        parallel: bool = True,
    ):
        self.plan = plan
        self.affine = affine if affine is not None else identity_affine(plan.channels)
        if isinstance(kernel, str):
            self.kernel = get_kernel(kernel)
        else:
            self.kernel = kernel
        self.store = store if isinstance(store, CheckpointStore) else (
            CheckpointStore(store) if store is not None else None
        )
        self.parallel = parallel
        self.step = 0
        self.completed_batch_ids: list[str] = []

    @classmethod
    def from_store(
        cls,
        store: CheckpointStore | str | Path,
        kernel: Any | str = "auto",
        parallel: bool = True,
    ) -> "DistributedGroupNorm":
        checkpoint_store = store if isinstance(store, CheckpointStore) else CheckpointStore(store)
        state = checkpoint_store.read_checkpoint()
        plan = GroupPlan.from_dict(state["plan"])
        affine = checkpoint_store.load_affine(plan.channels)
        coordinator = cls(plan=plan, affine=affine, kernel=kernel, store=checkpoint_store, parallel=parallel)
        coordinator.step = int(state.get("step", 0))
        coordinator.completed_batch_ids = checkpoint_store.completed_batch_ids()
        return coordinator

    def _run_nodes(self, function: Any, nodes: Sequence[NodeRuntime]) -> list[Any]:
        if self.parallel and len(nodes) > 1:
            with ThreadPoolExecutor(max_workers=len(nodes), thread_name_prefix="dcgn-node") as executor:
                return list(executor.map(function, nodes))
        return [function(node) for node in nodes]

    def _collect_statistics(
        self, node: NodeRuntime, batch_id: str, topology_hash: str, plan_fingerprint: str
    ) -> tuple[str, list[FamilyStats], bool]:
        contribution_path = None
        if self.store is not None:
            contribution_path = self.store.contribution_path(
                batch_id, topology_hash, node.node_id
            )
            if contribution_path.is_file():
                payload = self.store.read_contribution(batch_id, topology_hash, node.node_id)
                if payload.get("plan_fingerprint") != plan_fingerprint:
                    raise CheckpointError(
                        f"cached contribution for node {node.node_id} uses another GroupPlan"
                    )
                stats = [FamilyStats.from_dict(item) for item in payload["stats"]]
                return node.node_id, stats, True

        stats = node.compute_stats(self.kernel, self.plan)
        if self.store is not None:
            payload = {
                "node_id": node.node_id,
                "plan_fingerprint": plan_fingerprint,
                "shard": node.shard.to_dict(),
                "stats": [item.to_dict() for item in stats],
            }
            self.store.write_contribution(batch_id, topology_hash, payload)
        return node.node_id, stats, False

    def run_batch(
        self,
        batch_id: str,
        nodes: Sequence[NodeRuntime],
        sample_count: int,
        spatial_count: int,
        *,
        assemble_output: bool = True,
        persist: bool = True,
    ) -> BatchResult:
        if not nodes:
            raise TopologyError("at least one node is required")
        shards = [node.shard for node in nodes]
        validate_partition(shards, sample_count, spatial_count)
        if any(node.node_id != node.shard.node_id for node in nodes):
            raise TopologyError("NodeRuntime node_id does not match its ShardSpec")

        has_upstream = [node.dout is not None for node in nodes]
        if any(has_upstream) and not all(has_upstream):
            raise TopologyError("all nodes must provide dout or none must provide it")

        for node in nodes:
            node.bind_plan(self.plan)

        plan_fingerprint = self.plan.fingerprint()
        topology_hash = topology_fingerprint(shards)

        collected = self._run_nodes(
            lambda node: self._collect_statistics(
                node, batch_id, topology_hash, plan_fingerprint
            ),
            nodes,
        )
        collected.sort(key=lambda item: item[0])

        merged: dict[tuple[int, str | int], FamilyStats] = {
            (sample_id, group_id): FamilyStats(sample_id=sample_id, group_id=group_id)
            for sample_id in range(sample_count)
            for group_id in self.plan.group_ids
        }
        reused_nodes: list[str] = []
        computed_nodes: list[str] = []
        for node_id, stats, reused in collected:
            (reused_nodes if reused else computed_nodes).append(node_id)
            for family_stats in stats:
                key = (family_stats.sample_id, family_stats.group_id)
                if key not in merged:
                    raise CheckpointError(f"node {node_id} returned unknown identity {key}")
                merged[key].merge(family_stats)

        local_gradients = self._run_nodes(
            lambda node: node.apply_affine(self.kernel, self.plan, merged, self.affine),
            nodes,
        )
        gradient_by_node = {
            node.node_id: gradients for node, gradients in zip(nodes, local_gradients, strict=True)
        }
        gamma_grad = array("d", [0.0]) * self.plan.channels
        beta_grad = array("d", [0.0]) * self.plan.channels
        if all(has_upstream):
            for node in sorted(nodes, key=lambda item: item.node_id):
                gradients = gradient_by_node[node.node_id]
                assert gradients is not None
                for index, value in enumerate(gradients.gamma_grad):
                    gamma_grad[index] += value
                for index, value in enumerate(gradients.beta_grad):
                    beta_grad[index] += value

        output: array[float] | None = None
        if assemble_output:
            output = array("d", [0.0]) * (
                sample_count * self.plan.channels * spatial_count
            )
            for node in sorted(nodes, key=lambda item: item.node_id):
                shard = node.shard
                local_spatial = shard.spatial_count
                for local_sample in range(shard.sample_count):
                    global_sample = shard.sample_start + local_sample
                    for channel in range(self.plan.channels):
                        local_start = (
                            (local_sample * self.plan.channels + channel) * local_spatial
                        )
                        global_start = (
                            (global_sample * self.plan.channels + channel) * spatial_count
                            + shard.spatial_start
                        )
                        output[global_start : global_start + local_spatial] = node.x[
                            local_start : local_start + local_spatial
                        ]

        result = BatchResult(
            batch_id=batch_id,
            plan_fingerprint=plan_fingerprint,
            topology_fingerprint=topology_hash,
            family_stats=merged,
            gamma_grad=gamma_grad,
            beta_grad=beta_grad,
            node_outputs={node.node_id: node.x for node in nodes},
            output=output,
            group_identity_order=self.plan.group_ids,
            empty_group_ids=self.plan.empty_group_ids,
            coverage_checks={
                "node_count": len(nodes),
                "node_ids": [node.node_id for node in sorted(nodes, key=lambda n: n.node_id)],
                "sample_count": sample_count,
                "spatial_count": spatial_count,
                "all_cells_covered_once": True,
                "reused_journal_nodes": sorted(reused_nodes),
                "computed_nodes": sorted(computed_nodes),
                "kernel": self.kernel.version(),
                "extra_workspace_bytes_per_node_max": self.estimate_workspace_bytes(nodes[0]),
            },
        )

        if persist and self.store is not None:
            self.step += 1
            state = {
                "step": self.step,
                "last_batch_id": batch_id,
                "plan": self.plan.to_dict(),
                "last_topology_fingerprint": topology_hash,
                "last_family_stats": [stats.to_dict() for stats in merged.values()],
            }
            self.store.write_affine(self.affine)
            self.store.write_checkpoint(state)
            self.store.mark_batch_completed(batch_id, result.to_summary())
            if batch_id not in self.completed_batch_ids:
                self.completed_batch_ids.append(batch_id)

        return result

    def estimate_workspace_bytes(self, node: NodeRuntime) -> int:
        """Count DCGN-allocated non-activation workspace for one node."""

        group_count = len(self.plan.groups)
        family_count = node.shard.sample_count * group_count
        stats_bytes = family_count * (8 * 2 + 8)  # means, M2, int64 counts
        broadcast_bytes = family_count * 8 * 2
        gradient_bytes = self.plan.channels * 8 * 2 if node.dout is not None else 0
        return stats_bytes + broadcast_bytes + gradient_bytes

    def apply_sgd(self, gradients: AffineGradients | BatchResult, learning_rate: float) -> None:
        gamma_grad = gradients.gamma_grad
        beta_grad = gradients.beta_grad
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        for index in range(self.plan.channels):
            self.affine.gamma[index] -= learning_rate * gamma_grad[index]
            self.affine.beta[index] -= learning_rate * beta_grad[index]

    def persist_state(self, batch_id: str, topology_hash: str, result: BatchResult) -> None:
        if self.store is None:
            raise CheckpointError("coordinator has no checkpoint store")
        state = {
            "step": self.step,
            "last_batch_id": batch_id,
            "plan": self.plan.to_dict(),
            "last_topology_fingerprint": topology_hash,
            "last_family_stats": [stats.to_dict() for stats in result.family_stats.values()],
        }
        self.store.write_affine(self.affine)
        self.store.write_checkpoint(state)
