import torch

import qat_perchannel as qat
from qat_perchannel.distributed import (
    aggregate_grad_dicts,
    partition_from_assignment,
    partition_sample_indices,
    run_partition_equivalence,
)


def test_partition_shapes_cover_empty_and_odd_tails():
    assert [len(shard) for shard in partition_sample_indices(17, units=4)] == [5, 4, 4, 4]
    explicit = partition_sample_indices(
        37, sizes=[0, 1, 2, 3, 5, 7, 11, 8]
    )
    assert [len(shard) for shard in explicit] == [0, 1, 2, 3, 5, 7, 11, 8]
    assert sum(len(shard) for shard in explicit) == 37
    assert explicit[0] == ()
    assert explicit[-1] == tuple(range(29, 37))

    round_robin = partition_sample_indices(10, units=3, strategy="round_robin")
    assert round_robin == [(0, 3, 6, 9), (1, 4, 7), (2, 5, 8)]

    assignment = partition_from_assignment([0, 1, 0, 2, 1, 0], units=3)
    assert assignment == [(0, 2, 5), (1, 4), (3,)]


def test_arbitrary_sample_partitions_match_single_machine_float64():
    torch.manual_seed(20261211)
    n, in_features, out_features = 37, 5, 3
    x = torch.randn(n, in_features, dtype=torch.float64)
    y = torch.randn(n, out_features, dtype=torch.float64)

    template = qat.QuantizedLinear(
        in_features,
        out_features,
        backend="blocked",
        channel_block=3,
    ).double()

    partitions = [
        partition_sample_indices(n, units=1),
        partition_sample_indices(n, units=4, strategy="contiguous"),
        partition_sample_indices(n, sizes=[0, 1, 2, 3, 5, 7, 11, 8]),
        partition_sample_indices(n, units=5, strategy="round_robin"),
        partition_from_assignment([i % 3 for i in range(n)], units=3),
        partition_from_assignment([0] * 10 + [1] * 27, units=2),
        partition_sample_indices(n, units=7, strategy="random_contiguous", seed=9),
    ]

    report = run_partition_equivalence(
        template,
        x,
        y,
        partitions,
        accumulation_dtype=torch.float64,
    )

    assert report["passed"], report
    assert report["global_max_gradient_abs_diff"] < 1e-6
    assert report["global_max_quantization_diff"] == 0.0
    for topology in report["topologies"]:
        assert topology["shard_sizes"] is not None
        assert abs(topology["loss_sum"] - topology["baseline_loss_sum"]) < 1e-8


def test_float32_canonical_sample_partition_contract_is_within_one_millionth():
    torch.manual_seed(77)
    n, in_features, out_features = 17, 4, 3
    x = (torch.randn(n, in_features) * 0.1)
    y = (torch.randn(n, out_features) * 0.1)
    template = qat.QuantizedLinear(
        in_features, out_features, backend="blocked", channel_block=2
    )
    partitions = [
        partition_sample_indices(n, units=1),
        partition_sample_indices(n, units=3),
        partition_sample_indices(n, sizes=[0, 1, 5, 11]),
        partition_sample_indices(n, units=4, strategy="round_robin"),
    ]
    report = run_partition_equivalence(
        template,
        x,
        y,
        partitions,
        accumulation_dtype=torch.float32,
        gradient_mode="sample_canonical",
    )
    assert report["global_max_gradient_abs_diff"] < 1e-6, report
    assert report["global_max_quantization_diff"] == 0.0
    assert report["global_max_gradient_abs_diff"] == 0.0


def test_gradient_aggregation_order_is_canonical_and_dtype_preserved():
    grads = [
        {"w": torch.tensor([1.0, 2.0])},
        {"w": torch.tensor([3.0, 4.0])},
        {"w": torch.tensor([5.0, 6.0])},
    ]
    aggregated = aggregate_grad_dicts(grads, accumulation_dtype=torch.float64)
    assert aggregated["w"].dtype == torch.float32
    assert torch.equal(aggregated["w"], torch.tensor([9.0, 12.0]))
