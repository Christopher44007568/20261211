from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from distill_shard.native import NativeKDKernel, build_native_library
from distill_shard.numeric import (
    assert_close_float64,
    kd_loss_and_logit_gradient,
    stable_softmax,
)
from distill_shard.scenarios import (
    build_adversarial_scenario,
    centralized_numpy_reference,
    centralized_torch_reference,
    make_student_from_state,
)
from distill_shard.shards import TeacherRegistry
from distill_shard.storage import read_shards_jsonl, write_shards_jsonl
from distill_shard.trainer import DistillationTrainer


def test_extreme_temperature_softmax_is_stable_and_masks_omitted_classes() -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(5, 6))
    logits[0, 2] = -np.inf
    for temperature in (1e-6, 0.1, 10.0, 1e6):
        probabilities = stable_softmax(logits, temperature)
        assert probabilities.shape == logits.shape
        assert np.all(np.isfinite(probabilities[np.isfinite(probabilities)]))
        assert np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)
        assert probabilities[0, 2] == 0.0
        assert np.all(probabilities >= 0.0)


def test_kd_logit_gradient_matches_finite_difference() -> None:
    rng = np.random.default_rng(11)
    student = rng.normal(size=(4, 6))
    teacher = rng.normal(size=(4, 6))
    temperature = 2.5
    result = kd_loss_and_logit_gradient(student, teacher, temperature)
    epsilon = 1e-6
    for row, column in ((0, 0), (1, 3), (3, 5)):
        plus = student.copy()
        minus = student.copy()
        plus[row, column] += epsilon
        minus[row, column] -= epsilon
        loss_plus = kd_loss_and_logit_gradient(plus, teacher, temperature).loss
        loss_minus = kd_loss_and_logit_gradient(minus, teacher, temperature).loss
        numerical_gradient = (loss_plus - loss_minus) / (2.0 * epsilon)
        assert abs(numerical_gradient - result.d_student_logits[row, column]) < 2e-7


def test_adversarial_scenario_matches_independent_oracle() -> None:
    scenario = build_adversarial_scenario()
    registry = scenario.build_registry(include_pending=True)
    torch_reference = centralized_torch_reference(scenario, 10.0, registry=registry)
    reference = torch_reference or centralized_numpy_reference(
        scenario, 10.0, registry=registry
    )

    specs = [
        ("numpy", {"backend": "numpy", "parallel_shards": False}),
        ("native-single", {"backend": "native", "parallel_shards": False}),
        ("native-parallel", {"backend": "auto", "parallel_shards": True}),
    ]
    for name, options in specs:
        trainer = DistillationTrainer(
            make_student_from_state(scenario),
            TeacherRegistry.from_state(registry.export_state()),
            temperature=10.0,
            **options,
        )
        result = trainer.run_batch(
            f"test-{name}",
            scenario.student_order,
            scenario.x_in_student_order,
            temperature=10.0,
            apply_optimizer=False,
        )
        assert_close_float64(
            np.asarray([result.loss]), np.asarray([reference["loss"]])
        )
        assert_close_float64(result.student_logits, reference["student_logits"])
        for parameter in ("w1", "b1", "w2", "b2"):
            assert_close_float64(
                getattr(result.gradients, parameter),
                reference["gradients"][parameter],
            )


def test_pending_late_shard_cannot_be_used_before_confirmation() -> None:
    scenario = build_adversarial_scenario()
    registry = scenario.build_registry()
    trainer = DistillationTrainer(
        make_student_from_state(scenario), registry, backend="numpy"
    )
    before = trainer.student.state_dict()
    with pytest.raises(Exception, match="not confirmed"):
        trainer.run_batch(
            "pending-batch",
            scenario.student_order,
            scenario.x_in_student_order,
            apply_optimizer=False,
        )
    for name, array in before.items():
        assert np.array_equal(trainer.student.state_dict()[name], array)
    registry.confirm(scenario.late_shard_id)
    assert registry.summary()["pending_shards"] == 0
    result = trainer.run_batch(
        "confirmed-batch",
        scenario.student_order,
        scenario.x_in_student_order,
        apply_optimizer=False,
    )
    assert result.student_logits.shape == (len(scenario.sample_ids), scenario.num_classes)


def test_teacher_identity_matrix_follows_sample_ids_under_reversal() -> None:
    scenario = build_adversarial_scenario()
    registry = scenario.build_registry(include_pending=True)
    order = scenario.student_order
    reversed_order = list(reversed(order))
    canonical, _ = registry.build_dense_teacher(order)
    reversed_matrix, _ = registry.build_dense_teacher(reversed_order)
    reversed_position = {sample_id: index for index, sample_id in enumerate(reversed_order)}
    for position, sample_id in enumerate(order):
        assert np.array_equal(canonical[position], reversed_matrix[reversed_position[sample_id]])


def test_empty_shard_jsonl_roundtrip_preserves_shape(tmp_path: Path) -> None:
    scenario = build_adversarial_scenario()
    path = tmp_path / "shards.jsonl"  # type: ignore[operator]
    write_shards_jsonl(path, scenario.shards)
    loaded = read_shards_jsonl(path)
    empty = next(shard for shard in loaded if shard.shard_id == "shard-empty")
    assert empty.is_empty
    assert empty.logits.shape == (0, 2)
    late = next(shard for shard in loaded if shard.shard_id == "shard-late")
    assert len(late.sample_ids) == 8
    assert late.logits.shape == (8, 6)


def test_checkpoint_recovery_replays_teacher_without_trajectory_drift(tmp_path: Path) -> None:
    scenario = build_adversarial_scenario()
    order = scenario.student_order
    batch0 = order[:16]
    batch1 = order[16:]
    x0 = np.stack([scenario.x_by_id[s] for s in batch0])
    x1 = np.stack([scenario.x_by_id[s] for s in batch1])

    continuous_registry = TeacherRegistry.from_state(
        scenario.build_registry(include_pending=True).export_state()
    )
    continuous = DistillationTrainer(
        make_student_from_state(scenario),
        continuous_registry,
        backend="numpy",
        learning_rate=0.05,
        momentum=0.9,
    )
    continuous.run_batch("cp-b0", batch0, x0)
    continuous_b1 = continuous.run_batch("cp-b1", batch1, x1)
    continuous_final = continuous.student.state_dict()

    resumed_registry = TeacherRegistry.from_state(
        scenario.build_registry(include_pending=True).export_state()
    )
    resumed = DistillationTrainer(
        make_student_from_state(scenario),
        resumed_registry,
        backend="numpy",
        learning_rate=0.05,
        momentum=0.9,
    )
    resumed.run_batch("cp-b0", batch0, x0)
    checkpoint = tmp_path / "checkpoint"  # type: ignore[operator]
    resumed.save_checkpoint(checkpoint)

    loaded = DistillationTrainer.load_checkpoint(checkpoint, backend="numpy")
    receipts = [loaded.registry.offer(shard) for shard in scenario.confirmed_shards()]
    assert sum(receipt.duplicate for receipt in receipts) == len(scenario.shards)
    recovered_b1 = loaded.run_batch("cp-b1", batch1, x1)

    assert_close_float64(recovered_b1.loss, continuous_b1.loss)
    assert_close_float64(recovered_b1.student_logits, continuous_b1.student_logits)
    for name in ("w1", "b1", "w2", "b2"):
        assert_close_float64(
            getattr(recovered_b1.gradients, name),
            getattr(continuous_b1.gradients, name),
        )
        assert np.array_equal(
            loaded.student.state_dict()[name], continuous_final[name]
        )


def test_parallel_shard_reduction_matches_single_native_kernel() -> None:
    build_native_library()
    kernel = NativeKDKernel()
    rng = np.random.default_rng(19)
    n, d, h, c = 24, 4, 8, 5
    x = np.ascontiguousarray(rng.normal(size=(n, d)))
    w1 = np.ascontiguousarray(rng.normal(size=(d, h)))
    b1 = np.zeros(h)
    w2 = np.ascontiguousarray(rng.normal(size=(h, c)))
    b2 = np.zeros(c)
    teacher = np.ascontiguousarray(rng.normal(size=(n, c)))

    single = kernel.step(x, w1, b1, w2, b2, teacher, 3.0, thread_count=1)
    from distill_shard.parallel import parallel_native_kd_step

    groups = [np.arange(0, 8), np.arange(8, 16), np.arange(16, 24)]
    parallel = parallel_native_kd_step(
        kernel, x, w1, b1, w2, b2, teacher, 3.0, groups, max_workers=3
    )
    assert abs(single["loss"] - parallel["loss"]) < 1e-12
    assert np.max(np.abs(single["student_logits"] - parallel["student_logits"])) < 1e-12
    for name in ("w1", "b1", "w2", "b2"):
        assert np.max(np.abs(single["gradients"][name] - parallel["gradients"][name])) < 1e-12
