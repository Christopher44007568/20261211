from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from group_clipper._runtime import ensure_numpy

ensure_numpy()

import numpy as np

from group_clipper import (
    DurableGroupClipper,
    InjectedFault,
    ParamGroup,
    ProcessActorClipper,
    ProcessParallelClipper,
    SerialGroupClipper,
    ThreadGroupClipper,
    clip_group,
)
from group_clipper.core import max_relative_error, stable_group_norm

ROOT = Path(__file__).resolve().parent.parent


def clone_group(group: ParamGroup) -> ParamGroup:
    return ParamGroup(
        group_id=group.group_id,
        params=[array.copy() for array in group.params],
        grads=[array.copy() for array in group.grads],
        max_norm=group.max_norm,
        learning_rate=group.learning_rate,
        metadata=dict(group.metadata),
    )


def clone_groups(groups: list[ParamGroup]) -> list[ParamGroup]:
    return [clone_group(group) for group in groups]


def make_basic_groups() -> list[ParamGroup]:
    tiny = ParamGroup(
        "tiny-norm",
        [np.array([1e-300, -2e-300, 1e-300], dtype=np.float64)],
        [np.array([1e-300, -2e-300, 1e-300], dtype=np.float64)],
        max_norm=1e-299,
        learning_rate=0.01,
    )
    one = ParamGroup(
        "single",
        [np.array([0.7, -1.3], dtype=np.float64)],
        [np.array([3.0, 4.0], dtype=np.float64)],
        max_norm=2.0,
        learning_rate=0.1,
    )
    mixed = ParamGroup(
        "mixed-sizes",
        [
            np.arange(2, dtype=np.float64),
            np.linspace(-1.0, 1.0, 17, dtype=np.float64),
            np.random.default_rng(3).normal(size=1000),
        ],
        [
            np.array([1.0, 1.0]),
            np.linspace(-2.0, 2.0, 17),
            np.random.default_rng(4).normal(scale=0.01, size=1000),
        ],
        max_norm=0.37,
        learning_rate=0.003,
    )
    scale_a = ParamGroup(
        "scale-a",
        [np.full(123, 0.25), np.full(456, -0.1)],
        [np.full(123, 2.0), np.full(456, -3.0)],
        max_norm=0.01,
        learning_rate=0.02,
    )
    scale_b = ParamGroup(
        "scale-b",
        [np.full(77, 3.0), np.full(88, -2.0)],
        [np.full(77, 0.001), np.full(88, -0.002)],
        max_norm=10.0,
        learning_rate=0.001,
    )
    empty = ParamGroup("empty", [], [], max_norm=1.0, learning_rate=0.01)
    zero_tensors = ParamGroup(
        "zero-sized-tensors",
        [np.zeros(0, dtype=np.float64), np.zeros((0, 2), dtype=np.float64)],
        [np.zeros(0, dtype=np.float64), np.zeros((0, 2), dtype=np.float64)],
        max_norm=1.0,
        learning_rate=0.01,
    )
    return [tiny, one, mixed, scale_a, scale_b, empty, zero_tensors]


def schedule_for(groups: list[ParamGroup], step: int) -> dict[tuple[str, int], np.ndarray]:
    schedule: dict[tuple[str, int], np.ndarray] = {}
    rng = np.random.default_rng(9000 + step * 101)
    for group in groups:
        for index, shape_array in enumerate(group.grads):
            shape = shape_array.shape
            scale = float(10 ** rng.uniform(-8.0, 2.0))
            schedule[(group.group_id, index)] = rng.normal(scale=scale, size=shape).astype(np.float64)
    return schedule


def assign_schedule(groups: list[ParamGroup], step: int) -> None:
    schedule = schedule_for(groups, step)
    for group in groups:
        group.grads = [
            schedule[(group.group_id, index)].copy()
            for index in range(len(group.grads))
        ]


def parameter_snapshot(groups: list[ParamGroup]) -> dict[str, list[np.ndarray]]:
    return {
        group.group_id: [parameter.copy() for parameter in group.params]
        for group in groups
    }


class NormTests(unittest.TestCase):
    def test_stable_norm_handles_extreme_and_empty_values(self) -> None:
        values = np.array([1e-300, -2e-300, 1e-300])
        norm = stable_group_norm([values])
        self.assertAlmostEqual(norm, 2.4494897427831782e-300, delta=1e-315)
        self.assertEqual(stable_group_norm([np.zeros((0, 3))]), 0.0)
        self.assertEqual(stable_group_norm([np.zeros(10), np.array([])]), 0.0)

        rng = np.random.default_rng(12)
        arrays = [rng.normal(size=1000), rng.normal(size=(37, 5))]
        expected = float(np.linalg.norm(np.concatenate([a.ravel() for a in arrays])))
        actual = stable_group_norm(arrays, chunk_elements=128)
        self.assertLess(max_relative_error(np.array([expected]), np.array([actual])), 1e-12)

    def test_group_clip_uses_only_its_own_tensors(self) -> None:
        group_a = ParamGroup("a", [np.zeros(2)], [np.array([3.0, 4.0])], max_norm=2.0)
        group_b = ParamGroup("b", [np.zeros(1)], [np.array([100.0])], max_norm=10.0)
        records = SerialGroupClipper().step([group_a, group_b], 0)
        record_a = records[0]
        record_b = records[1]

        self.assertAlmostEqual(record_a.pre_gradient_norm, 5.0)
        self.assertAlmostEqual(record_a.clip_coefficient, 0.4)
        self.assertAlmostEqual(record_a.post_gradient_norm, 2.0)
        np.testing.assert_allclose(group_a.grads[0], [1.2, 1.6], rtol=1e-14)

        self.assertAlmostEqual(record_b.pre_gradient_norm, 100.0)
        self.assertAlmostEqual(record_b.clip_coefficient, 0.1)
        self.assertAlmostEqual(record_b.post_gradient_norm, 10.0)
        np.testing.assert_allclose(group_b.grads[0], [10.0], rtol=1e-14)

    def test_clip_only_leaves_parameters_unchanged(self) -> None:
        parameters = np.array([1.0, 2.0], dtype=np.float64)
        gradients = np.array([3.0, 4.0], dtype=np.float64)
        group = ParamGroup(
            "clip-only",
            [parameters],
            [gradients],
            max_norm=2.0,
            learning_rate=0.5,
        )
        record = clip_group(group, 0)
        np.testing.assert_allclose(parameters, [1.0, 2.0])
        np.testing.assert_allclose(gradients, [1.2, 1.6], rtol=1e-14)
        self.assertEqual(record.update_norm, 0.0)
        self.assertEqual(record.parameter_norm_after, record.parameter_norm_before)


class TrajectoryEquivalenceTests(unittest.TestCase):
    def test_thread_path_matches_serial_trajectory(self) -> None:
        reference = make_basic_groups()
        parallel = clone_groups(reference)
        runner = ThreadGroupClipper(workers=4)
        tolerance = 1e-10

        for step in range(4):
            assign_schedule(reference, step)
            assign_schedule(parallel, step)
            reference_records = SerialGroupClipper().step(reference, step)
            parallel_records = runner.step(parallel, step)

            self.assertEqual(
                [(r.group_id, r.step) for r in reference_records],
                [(r.group_id, r.step) for r in parallel_records],
            )
            for expected, actual in zip(reference_records, parallel_records):
                for field in [
                    "pre_gradient_norm",
                    "post_gradient_norm",
                    "clip_coefficient",
                    "parameter_norm_before",
                    "update_norm",
                    "parameter_norm_after",
                ]:
                    with self.subTest(step=step, group=expected.group_id, field=field):
                        expected_value = getattr(expected, field)
                        actual_value = getattr(actual, field)
                        self.assertLess(
                            abs(expected_value - actual_value) / max(1e-300, abs(expected_value)),
                            tolerance,
                        )

            for reference_group, parallel_group in zip(reference, parallel):
                for expected_parameter, actual_parameter in zip(
                    reference_group.params, parallel_group.params
                ):
                    error = max_relative_error(expected_parameter, actual_parameter)
                    self.assertLess(error, tolerance)

    def test_process_pool_path_matches_serial_trajectory(self) -> None:
        reference = make_basic_groups()
        parallel = clone_groups(reference)
        with ProcessParallelClipper(workers=2) as runner:
            for step in range(3):
                assign_schedule(reference, step)
                assign_schedule(parallel, step)
                reference_records = SerialGroupClipper().step(reference, step)
                parallel_records = runner.step(parallel, step)
                for expected, actual in zip(reference_records, parallel_records):
                    self.assertLess(
                        max_relative_error(
                            np.array([expected.pre_gradient_norm]),
                            np.array([actual.pre_gradient_norm]),
                        ),
                        1e-10,
                    )
                for reference_group, parallel_group in zip(reference, parallel):
                    for expected_parameter, actual_parameter in zip(
                        reference_group.params, parallel_group.params
                    ):
                        self.assertLess(
                            max_relative_error(expected_parameter, actual_parameter),
                            1e-10,
                        )

    def test_process_actor_states_match_serial(self) -> None:
        reference = make_basic_groups()
        actor_groups = clone_groups(reference)
        with ProcessActorClipper(actor_groups, workers=2, chunk_elements=64) as runner:
            for step in range(3):
                reference_records = SerialGroupClipper(chunk_elements=64).step(reference, step)
                actor_records = runner.step(step, return_states=True)
                self.assertEqual(
                    [record.group_id for record in reference_records],
                    [record.group_id for record in actor_records],
                )
                states = runner.last_states[step]
                for expected, actual in zip(reference_records, actor_records):
                    self.assertLess(
                        abs(expected.post_gradient_norm - actual.post_gradient_norm)
                        / max(1e-300, abs(expected.post_gradient_norm)),
                        1e-10,
                    )
                for group in reference:
                    state = states[group.group_id]
                    for expected_parameter, actual_parameter in zip(group.params, state["params"]):
                        self.assertLess(
                            max_relative_error(expected_parameter, actual_parameter),
                            1e-10,
                        )


class RecoveryTests(unittest.TestCase):
    def test_in_process_fault_recovery_applies_step_once(self) -> None:
        with tempfile.TemporaryDirectory(prefix="group-clip-recovery-") as directory:
            initial = ParamGroup(
                "recovered",
                [np.array([1.0, 2.0, 3.0]), np.array([0.5, -0.25])],
                [np.array([4.0, 0.0, -3.0]), np.array([1.0, -2.0])],
                max_norm=3.0,
                learning_rate=0.05,
            )
            baseline = clone_group(initial)
            SerialGroupClipper().step([baseline], 0)

            group = clone_group(initial)
            clipper = DurableGroupClipper(directory)
            with self.assertRaises(InjectedFault):
                clipper.step_group(group, 0, fault_point="after_apply")

            self.assertIn((0, "recovered"), clipper.prepared_keys())
            self.assertNotIn((0, "recovered"), clipper.committed_keys())
            operation_id = clipper.journal.key_payloads("PREPARED")[(0, "recovered")]["plan"][
                "operation_id"
            ]
            self.assertTrue(clipper.checkpoints.exists(operation_id, "pre"))

            recovered = clipper.recover_group(group, 0)
            self.assertTrue(recovered.replayed)
            np.testing.assert_allclose(group.params[0], baseline.params[0], rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(group.params[1], baseline.params[1], rtol=1e-12, atol=1e-14)

            replay = clipper.recover_group(group, 0)
            self.assertTrue(replay.replayed)
            committed_events = [
                event
                for event in clipper.journal.read_events()
                if event["type"] == "COMMITTED" and event["group_id"] == "recovered"
            ]
            self.assertEqual(len(committed_events), 1)
            np.testing.assert_allclose(group.params[0], baseline.params[0], rtol=1e-12, atol=1e-14)

    def test_recovered_group_and_concurrent_group_keep_separate_norms(self) -> None:
        with tempfile.TemporaryDirectory(prefix="group-clip-concurrent-") as directory:
            group_a_initial = ParamGroup(
                "recovered-a",
                [np.array([1.0, 2.0, 3.0])],
                [np.array([10.0, 0.0, 0.0])],
                max_norm=1.0,
                learning_rate=0.01,
            )
            group_b_initial = ParamGroup(
                "concurrent-b",
                [np.array([1.0, 1.0])],
                [np.array([0.001, -0.002])],
                max_norm=10.0,
                learning_rate=0.01,
            )
            baseline_a = clone_group(group_a_initial)
            baseline_b = clone_group(group_b_initial)
            SerialGroupClipper().step([baseline_a, baseline_b], 0)

            group_a = clone_group(group_a_initial)
            group_b = clone_group(group_b_initial)
            first = DurableGroupClipper(directory)
            with self.assertRaises(InjectedFault):
                first.step_group(group_a, 0, fault_point="after_apply")

            barrier = threading.Barrier(2, timeout=5.0)

            def hook(point: str, group: ParamGroup, plan) -> None:  # noqa: ANN001
                if point == "after_apply" and group.group_id in {"recovered-a", "concurrent-b"}:
                    barrier.wait()

            clipper = DurableGroupClipper(directory, fault_hook=hook)
            with ThreadPoolExecutor(max_workers=2) as executor:
                future_a = executor.submit(clipper.step_group, group_a, 0)
                future_b = executor.submit(clipper.step_group, group_b, 0)
                record_a = future_a.result()
                record_b = future_b.result()

            self.assertTrue(record_a.replayed)
            self.assertFalse(record_b.replayed)
            self.assertAlmostEqual(record_a.pre_gradient_norm, 10.0)
            self.assertAlmostEqual(record_a.post_gradient_norm, 1.0)
            self.assertAlmostEqual(record_b.pre_gradient_norm, np.sqrt(5.0) * 1e-3)
            self.assertEqual(clipper.registry.get(0, "recovered-a").group_id, "recovered-a")
            self.assertEqual(clipper.registry.get(0, "concurrent-b").group_id, "concurrent-b")
            self.assertNotAlmostEqual(
                clipper.registry.get(0, "recovered-a").pre_gradient_norm,
                clipper.registry.get(0, "concurrent-b").pre_gradient_norm,
            )
            np.testing.assert_allclose(group_a.params[0], baseline_a.params[0], rtol=1e-12)
            np.testing.assert_allclose(group_b.params[0], baseline_b.params[0], rtol=1e-12)


class RecoveryCliSubprocessTests(unittest.TestCase):
    def test_real_process_crash_and_resume_matches_reference(self) -> None:
        with tempfile.TemporaryDirectory(prefix="group-clip-cli-") as directory:
            env = dict(os.environ)
            env["PYTHONPATH"] = "/home/hj/.local/lib/python3.12/site-packages" + os.pathsep + env.get("PYTHONPATH", "")
            module = "group_clipper.recovery_cli"
            subprocess.run(
                [sys.executable, "-m", module, "init", "--directory", directory],
                cwd=ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            crash = subprocess.run(
                [sys.executable, "-m", module, "crash-a", "--directory", directory],
                cwd=ROOT,
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(crash.returncode, 97, crash.stderr)
            resume = subprocess.run(
                [sys.executable, "-m", module, "resume", "--directory", directory],
                cwd=ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("\"resumed\": true", resume.stdout)

            records = json.loads((Path(directory) / "records.json").read_text())
            events = [json.loads(line) for line in (Path(directory) / "state/journal.jsonl").read_text().splitlines()]
            committed_a0 = [
                event
                for event in events
                if event["type"] == "COMMITTED"
                and event["group_id"] == "recovered-a"
                and event["step"] == 0
            ]
            self.assertEqual(len(committed_a0), 1)
            self.assertEqual(len(records), 9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
