import tempfile
import unittest
from pathlib import Path

import numpy as np

from tensor_relay.codec import encode_float32
from tensor_relay.protocol import LinkDisconnected
from tensor_relay.recovery import IdempotentReceiver, RecoveryLedger
from tensor_relay.transport import FaultInjectingLink, build_frame, deliver_with_retry
from tensor_relay.acceptance import run_recovery_matrix


class RecoveryTests(unittest.TestCase):
    def make_frame(self, message_id_prefix: str = "test"):
        tensor = np.zeros((2, 4, 8, 8), dtype=np.float32)
        tensor[0, 0, 0, 0] = 1.5
        payload = encode_float32(tensor, profile="sparse-zlib")
        frame = build_frame("session-test", 0, 0, payload)
        return tensor, frame

    def test_duplicate_frame_is_committed_once(self) -> None:
        ledger = RecoveryLedger()
        receiver = IdempotentReceiver(ledger)
        _tensor, frame = self.make_frame()

        first = receiver.receive(frame)
        second = receiver.receive(frame)

        self.assertFalse(first.duplicate)
        self.assertTrue(second.duplicate)
        self.assertEqual(ledger.unique_count, 1)
        self.assertEqual(ledger.duplicate_count, 1)
        self.assertEqual(ledger.records[0].message_id, frame.message_id)

    def test_disconnect_reconnect_and_lost_ack_do_not_double_count(self) -> None:
        ledger = RecoveryLedger()
        receiver = IdempotentReceiver(ledger)
        link = FaultInjectingLink("link-0", receiver)
        tensor, frame = self.make_frame("disconnect")

        link.disconnect()
        with self.assertRaises(LinkDisconnected):
            deliver_with_retry(link, frame)
        self.assertEqual(ledger.unique_count, 0)

        link.reconnect()
        received = deliver_with_retry(link, frame)
        self.assertFalse(received.duplicate)
        self.assertTrue(np.array_equal(tensor.view(np.uint32), received.tensor.view(np.uint32)))

        second_tensor = np.ones((2, 4, 8, 8), dtype=np.float32)
        second_payload = encode_float32(second_tensor, profile="sparse-zlib")
        second_frame = build_frame("session-test", 1, 0, second_payload)
        link.schedule_ack_loss(second_frame.message_id)

        retried = deliver_with_retry(link, second_frame)
        self.assertTrue(retried.duplicate)
        self.assertEqual(ledger.unique_count, 2)
        self.assertEqual(ledger.duplicate_count, 1)
        self.assertEqual(link.ack_losses, 1)
        self.assertGreater(link.retransmit_bytes, 0)

    def test_jsonl_ledger_reload_preserves_records(self) -> None:
        ledger = RecoveryLedger()
        receiver = IdempotentReceiver(ledger)
        _tensor, frame = self.make_frame()
        receiver.receive(frame)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.jsonl"
            ledger.write_jsonl(path)
            reloaded = RecoveryLedger.read_jsonl(path)

        self.assertEqual(reloaded.unique_count, 1)
        self.assertEqual(reloaded.records[0].message_id, frame.message_id)

    def test_full_node_matrix_recovery_budget_and_exactness(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = run_recovery_matrix(Path(directory))

        self.assertTrue(report["pass"])
        self.assertEqual(report["total_committed_records"], 140)
        self.assertEqual(report["total_duplicate_events"], 7)
        self.assertEqual(report["reloaded_records"], 140)
        for node in report["per_node"]:
            self.assertLess(node["record_fraction"], 0.15)
            self.assertTrue(node["exact_roundtrip"])
            self.assertEqual(
                node["committed_records"], node["expected_unique_records"]
            )


if __name__ == "__main__":
    unittest.main()
