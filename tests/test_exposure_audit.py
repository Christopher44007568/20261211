from __future__ import annotations

import json
import math
import random
import unittest

from exposure_audit import AuditConfig, AuditEvent, ExposureAuditor
from exposure_audit.reference import reference_window
from exposure_audit.stream import sliding_window_starts


def event(
    position: int,
    timestamp_ms: int,
    *,
    exposed: bool = True,
    label: float | None = None,
    event_id: str | int | None = None,
    request_id: str | int | None = None,
    item_id: str | int | None = None,
) -> AuditEvent:
    return AuditEvent(
        position=position,
        timestamp_ms=timestamp_ms,
        exposed=exposed,
        label=label,
        event_id=event_id,
        request_id=request_id,
        item_id=item_id,
    )


def assert_close(testcase: unittest.TestCase, actual: float | None, expected: object, tol: float = 1e-12) -> None:
    if expected is None:
        testcase.assertIsNone(actual)
        return
    expected_float = float(expected)
    testcase.assertIsNotNone(actual)
    testcase.assertTrue(
        math.isfinite(actual) and math.isclose(actual, expected_float, rel_tol=tol, abs_tol=1e-12),
        f"{actual!r} != {expected_float!r}",
    )


class CoreReferenceParityTests(unittest.TestCase):
    def test_handcrafted_position_rates_weights_and_ips(self) -> None:
        events: list[AuditEvent] = []

        # Position 1: 10 offered slots, 8 exposures, 4 positive outcomes.
        for index in range(10):
            exposed = index < 8
            label = 1.0 if index < 4 else 0.0
            events.append(
                event(
                    1,
                    index * 100,
                    exposed=exposed,
                    label=label,
                    event_id=f"p1-{index}",
                    request_id=f"request-1-{index}",
                    item_id=f"item-1-{index}",
                )
            )

        # Position 2: 10 offered slots, 5 exposures, 1 positive outcome.
        for index in range(10):
            exposed = index < 5
            label = 1.0 if index == 0 else 0.0
            events.append(
                event(
                    2,
                    1_000 + index * 100,
                    exposed=exposed,
                    label=label,
                    event_id=f"p2-{index}",
                    request_id=f"request-2-{index}",
                    item_id=f"item-2-{index}",
                )
            )

        # Exact repeated deliveries must not add counts or weights.
        events.append(events[0])
        events.append(
            {
                "position": 2,
                "timestamp_ms": 1_000,
                "exposed": True,
                "label": 1.0,
                "event_id": "p2-0",
                "request_id": "request-2-0",
                "item_id": "item-2-0",
            }
        )

        config = AuditConfig(window_ms=10_000, slide_ms=5_000)
        auditor = ExposureAuditor(config)
        contributed = auditor.update_many(events)
        self.assertEqual(contributed, 20)
        self.assertEqual(auditor.duplicate_events, 2)

        report = auditor.report_window(0, 10_000)
        reference = reference_window(events, 0, 10_000, config)

        self.assertEqual(report.status, "ok")
        self.assertEqual(reference.status, "ok")
        self.assertEqual(report.unique_events, 20)
        self.assertEqual(report.duplicate_events, 2)
        self.assertEqual(report.total_opportunities, 20)
        self.assertEqual(report.total_exposures, 13)
        self.assertEqual(report.ignored_unexposed_labels, 7)
        assert_close(self, report.raw_metric, reference.raw_metric)
        self.assertAlmostEqual(report.raw_metric, 5 / 13, places=12)
        assert_close(self, report.ips_corrected_metric, reference.ips_corrected_metric)
        self.assertAlmostEqual(report.ips_corrected_metric, 0.35, places=12)
        assert_close(
            self,
            report.self_normalized_ips_metric,
            reference.self_normalized_ips_metric,
        )
        self.assertAlmostEqual(report.self_normalized_ips_metric, 0.35, places=12)

        expected_positions = {
            1: (10, 8, 4.0, 0.8, 1.25, 5.0),
            2: (10, 5, 1.0, 0.5, 2.0, 2.0),
        }
        for position, (opportunities, exposures, label_sum, rate, weight, weighted_positive) in expected_positions.items():
            actual = report.positions[position]
            expected = reference.positions[position]
            self.assertEqual(actual.status, "ok")
            self.assertEqual(actual.opportunities, opportunities)
            self.assertEqual(actual.exposures, exposures)
            self.assertAlmostEqual(actual.label_sum, label_sum, places=12)
            assert_close(self, actual.observed_exposure_rate, expected.observed_exposure_rate)
            self.assertAlmostEqual(actual.observed_exposure_rate, rate, places=12)
            assert_close(self, actual.propensity_weight, expected.propensity_weight)
            self.assertAlmostEqual(actual.propensity_weight, weight, places=12)
            assert_close(self, actual.weighted_positive_sum, expected.weighted_positive_sum)
            self.assertAlmostEqual(actual.weighted_positive_sum, weighted_positive, places=12)

        # The report is JSON-serializable and has stable string keys.
        encoded = json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True)
        self.assertIn('"1"', encoded)

    def test_unshown_slots_are_not_negative_samples(self) -> None:
        events = [
            event(1, 0, exposed=False, label=0.0, event_id="hidden-1"),
            event(1, 10, exposed=False, label=0.0, event_id="hidden-2"),
            event(1, 20, exposed=True, label=1.0, event_id="shown-click"),
            event(1, 30, exposed=True, label=0.0, event_id="shown-no-click"),
        ]
        auditor = ExposureAuditor(AuditConfig(window_ms=1_000))
        auditor.update_many(events)
        report = auditor.report_window(0, 1_000)

        position = report.positions[1]
        self.assertEqual(position.opportunities, 4)
        self.assertEqual(position.exposures, 2)
        self.assertEqual(position.label_sum, 1.0)
        self.assertEqual(report.ignored_unexposed_labels, 2)
        self.assertAlmostEqual(report.raw_metric, 0.5, places=12)
        # O=4, E=2, weight=2; weighted positive is 2 and IPS denominator is 4.
        self.assertAlmostEqual(report.ips_corrected_metric, 0.5, places=12)


class StatusBoundaryTests(unittest.TestCase):
    def test_empty_exposure_has_distinct_status_from_zero_weight(self) -> None:
        empty_events = [
            event(1, index * 10, exposed=False, label=0.0, event_id=f"empty-{index}")
            for index in range(4)
        ]
        empty_auditor = ExposureAuditor(AuditConfig(window_ms=1_000))
        empty_auditor.declare_position(9)
        empty_auditor.update_many(empty_events)
        empty_report = empty_auditor.report_window(0, 1_000)
        empty_position = empty_report.positions[1]
        declared_position = empty_report.positions[9]

        self.assertEqual(empty_position.status, "empty_exposure")
        self.assertEqual(empty_position.observed_exposure_rate, 0.0)
        self.assertEqual(empty_position.propensity, 0.0)
        self.assertIsNone(empty_position.propensity_weight)
        self.assertIsNone(empty_position.weighted_positive_sum)
        self.assertEqual(empty_report.status, "empty_exposure")
        self.assertIsNone(empty_report.ips_corrected_metric)
        self.assertEqual(empty_report.ignored_unexposed_labels, 4)
        self.assertEqual(declared_position.status, "no_opportunity")

        zero_prop_events = [
            event(2, 0, exposed=True, label=1.0, event_id="zp-1"),
            event(2, 10, exposed=True, label=0.0, event_id="zp-2"),
            event(2, 20, exposed=False, label=0.0, event_id="zp-3"),
            event(2, 30, exposed=False, label=0.0, event_id="zp-4"),
        ]
        zp_config = AuditConfig(
            window_ms=1_000,
            weight_source="propensity",
            propensities={2: 0.0},
        )
        zp_auditor = ExposureAuditor(zp_config)
        zp_auditor.update_many(zero_prop_events)
        zp_report = zp_auditor.report_window(0, 1_000)
        zp_position = zp_report.positions[2]

        self.assertEqual(zp_position.status, "zero_propensity")
        self.assertEqual(zp_position.observed_exposure_rate, 0.5)
        self.assertEqual(zp_position.propensity, 0.0)
        self.assertIsNone(zp_position.propensity_weight)
        self.assertEqual(zp_report.status, "zero_propensity_weight")
        self.assertIsNone(zp_report.ips_corrected_metric)

        zero_weight_events = [
            event(3, 0, exposed=True, label=1.0, event_id="zw-1"),
            event(3, 10, exposed=True, label=0.0, event_id="zw-2"),
            event(3, 20, exposed=False, label=0.0, event_id="zw-3"),
            event(3, 30, exposed=False, label=0.0, event_id="zw-4"),
        ]
        zw_config = AuditConfig(window_ms=1_000, weight_source="weight", weights={3: 0.0})
        zw_auditor = ExposureAuditor(zw_config)
        zw_auditor.update_many(zero_weight_events)
        zw_report = zw_auditor.report_window(0, 1_000)
        zw_position = zw_report.positions[3]

        self.assertEqual(zw_position.status, "zero_propensity_weight")
        self.assertEqual(zw_position.observed_exposure_rate, 0.5)
        self.assertEqual(zw_position.propensity_weight, 0.0)
        self.assertEqual(zw_position.weighted_positive_sum, 0.0)
        self.assertEqual(zw_report.status, "zero_propensity_weight")

        statuses = {empty_position.status, zp_position.status, zw_position.status}
        self.assertEqual(statuses, {"empty_exposure", "zero_propensity", "zero_propensity_weight"})

    def test_missing_outcome_is_not_treated_as_zero_label(self) -> None:
        events = [
            event(1, 0, exposed=True, label=1.0, event_id="known"),
            event(1, 10, exposed=True, label=None, event_id="missing"),
        ]
        strict = ExposureAuditor(AuditConfig(window_ms=1_000))
        strict.update_many(events)
        strict_report = strict.report_window(0, 1_000)
        self.assertEqual(strict_report.positions[1].status, "missing_outcome")
        self.assertEqual(strict_report.positions[1].missing_labels, 1)
        self.assertIsNone(strict_report.raw_metric)
        self.assertIsNone(strict_report.ips_corrected_metric)
        self.assertAlmostEqual(strict_report.positions[1].position_outcome_rate, 1.0)

        relaxed = ExposureAuditor(
            AuditConfig(window_ms=1_000, require_complete_labels=False)
        )
        relaxed.update_many(events)
        relaxed_report = relaxed.report_window(0, 1_000)
        self.assertEqual(relaxed_report.status, "ok")
        self.assertAlmostEqual(relaxed_report.ips_corrected_metric, 0.5)

    def test_invalid_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AuditConfig(window_ms=0)
        with self.assertRaises(ValueError):
            AuditConfig(propensities={1: 1.5})
        with self.assertRaises(ValueError):
            AuditConfig(weights={1: -0.1})


class SlidingWindowTests(unittest.TestCase):
    def test_sliding_windows_match_reference_and_accept_late_events(self) -> None:
        timestamps = [0, 4_999, 5_000, 9_999, 10_000, 14_999]
        events = [
            event(1, timestamp, exposed=True, label=float(index % 2), event_id=f"w-{index}")
            for index, timestamp in enumerate(timestamps)
        ]
        config = AuditConfig(window_ms=10_000, slide_ms=5_000)
        starts = sliding_window_starts(0, 14_999, 10_000, 5_000)
        self.assertEqual(starts, [0, 5_000, 10_000])

        auditor = ExposureAuditor(config)
        auditor.update_many(events)

        for start in starts:
            stream_report = auditor.report_window(start, 10_000)
            reference_report = reference_window(events, start, start + 10_000, config)
            self.assertEqual(stream_report.status, reference_report.status)
            self.assertEqual(stream_report.total_opportunities, reference_report.total_opportunities)
            self.assertEqual(stream_report.total_exposures, reference_report.total_exposures)
            assert_close(
                self,
                stream_report.ips_corrected_metric,
                reference_report.ips_corrected_metric,
            )
            for position, expected in reference_report.positions.items():
                actual = stream_report.positions[position]
                assert_close(self, actual.observed_exposure_rate, expected.observed_exposure_rate)
                assert_close(self, actual.propensity_weight, expected.propensity_weight)
                assert_close(self, actual.weighted_positive_sum, expected.weighted_positive_sum)

        late_event = event(1, 4_000, exposed=True, label=1.0, event_id="late-4000")
        auditor.update(late_event)
        extended_events = events + [late_event]
        first_stream = auditor.report_window(0, 10_000)
        first_reference = reference_window(extended_events, 0, 10_000, config)
        self.assertEqual(first_stream.total_exposures, 5)
        assert_close(self, first_stream.ips_corrected_metric, first_reference.ips_corrected_metric)

        # The second window does not contain t=4000.
        second_stream = auditor.report_window(5_000, 10_000)
        second_reference = reference_window(extended_events, 5_000, 15_000, config)
        self.assertEqual(second_stream.total_exposures, 4)
        assert_close(self, second_stream.ips_corrected_metric, second_reference.ips_corrected_metric)

    def test_order_and_shard_partition_do_not_change_report(self) -> None:
        rng = random.Random(50079)
        events: list[AuditEvent] = []
        for index in range(400):
            position = rng.randrange(5)
            timestamp = rng.randrange(0, 30_000)
            exposed = rng.random() < 0.82
            label = rng.choice([0.0, 1.0]) if exposed else 0.0
            events.append(
                event(
                    position,
                    timestamp,
                    exposed=exposed,
                    label=label,
                    event_id=f"order-{index}",
                    request_id=f"request-{index // 7}",
                    item_id=f"item-{index % 19}",
                )
            )
        events.extend(events[:25])

        config = AuditConfig(window_ms=60_000, slide_ms=10_000)
        ordered = ExposureAuditor(config)
        ordered.update_many(events)
        ordered_report = json.dumps(ordered.snapshot().to_dict(), sort_keys=True)

        shuffled = events[:]
        rng.shuffle(shuffled)
        shuffled_auditor = ExposureAuditor(config)
        shuffled_auditor.update_many(shuffled)
        shuffled_report = json.dumps(shuffled_auditor.snapshot().to_dict(), sort_keys=True)
        self.assertEqual(ordered_report, shuffled_report)

        partitioned = ExposureAuditor(config)
        cut_points = [0, 97, 211, 333, len(events)]
        for left, right in zip(cut_points, cut_points[1:]):
            partitioned.update_many(events[left:right])
        partitioned_report = json.dumps(partitioned.snapshot().to_dict(), sort_keys=True)
        self.assertEqual(ordered_report, partitioned_report)

    def test_same_input_produces_byte_identical_json(self) -> None:
        events = [
            event(index % 4, index * 137, exposed=index % 5 != 0, label=float(index % 2), event_id=index)
            for index in range(120)
        ]
        config = AuditConfig(window_ms=100_000, slide_ms=20_000)
        first = ExposureAuditor(config)
        first.update_many(events)
        second = ExposureAuditor(config)
        second.update_many(list(reversed(events)))
        self.assertEqual(
            json.dumps(first.snapshot().to_dict(), sort_keys=True, ensure_ascii=False),
            json.dumps(second.snapshot().to_dict(), sort_keys=True, ensure_ascii=False),
        )


class StateAndInputTests(unittest.TestCase):
    def test_state_tracks_active_positions_and_duplicates_do_not_grow_counts(self) -> None:
        positions = 32
        events = []
        for index in range(50_000):
            events.append(
                event(
                    index % positions,
                    (index * 3_600_000) // 50_000,
                    exposed=index % 100 < 80,
                    label=float(index % 3 == 0) if index % 100 < 80 else None,
                    event_id=index,
                )
            )
        config = AuditConfig(window_ms=60_000, slide_ms=10_000, bucket_ms=10_000)
        auditor = ExposureAuditor(config)
        auditor.update_many(events)
        summary = auditor.state_summary()
        self.assertEqual(summary["active_positions"], positions)
        self.assertEqual(summary["accepted_events"], 50_000)
        self.assertLessEqual(summary["time_buckets"], positions * 361)

        auditor.update_many(events)
        summary = auditor.state_summary()
        self.assertEqual(summary["accepted_events"], 50_000)
        self.assertEqual(summary["duplicate_events"], 50_000)
        self.assertEqual(summary["active_positions"], positions)

    def test_mapping_aliases_seconds_and_tuple_input(self) -> None:
        auditor = ExposureAuditor(AuditConfig(time_unit="s", window_ms=10_000))
        accepted = auditor.update(
            {
                "position_id": 3,
                "timestamp": 12,
                "is_exposed": "true",
                "clicked": "1",
                "id": "mapping-id",
            }
        )
        self.assertTrue(accepted)
        report = auditor.report_window(10_000, 10_000)
        position = report.positions[3]
        self.assertEqual(position.opportunities, 1)
        self.assertEqual(position.exposures, 1)
        self.assertAlmostEqual(position.label_sum, 1.0)

        tuple_auditor = ExposureAuditor(AuditConfig(window_ms=1_000))
        self.assertTrue(tuple_auditor.update((4, 500, True, 0.0, "tuple-id")))
        self.assertFalse(tuple_auditor.update((4, 500, True, 0.0, "tuple-id")))
        self.assertEqual(tuple_auditor.duplicate_events, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
