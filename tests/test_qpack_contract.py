import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from qpack_decoder import (  # noqa: E402
    Decoder,
    DecompressionFailed,
    StreamBlocked,
)


def hx(text: str) -> bytes:
    return bytes.fromhex("".join(text.split()))


class QpackContractTests(unittest.TestCase):
    def test_rfc_b1_static_literal(self):
        with Decoder() as decoder:
            control, fields = decoder.feed_header(
                0, hx("0000 510b 2f696e6465782e68746d6c")
            )
            self.assertEqual(control, b"")
            self.assertEqual(fields, [(b":path", b"/index.html")])
            self.assertLess(decoder.memory_peak_bytes, 24 * 1024)

    def test_rfc_b2_dynamic_table_and_ack(self):
        encoder = hx(
            "3fbd01 "
            "c00f7777772e6578616d706c652e636f6d "
            "c10c2f73616d706c652f70617468"
        )
        block = hx("0381 10 11")
        with Decoder(4096, 16) as decoder:
            decoder.feed_encoder(encoder)
            self.assertEqual(decoder.insert_count, 2)
            self.assertEqual(decoder.dynamic_table_size, 106)
            self.assertEqual(decoder.dynamic_table_capacity, 220)
            control, fields = decoder.feed_header(4, block)
            self.assertEqual(control, bytes.fromhex("84"))
            self.assertEqual(
                fields,
                [
                    (b":authority", b"www.example.com"),
                    (b":path", b"/sample/path"),
                ],
            )
            self.assertLess(decoder.memory_peak_bytes, 24 * 1024)

    def test_blocking_resume_cancel_and_connection_isolation(self):
        encoder = hx(
            "3fbd01 "
            "c00f7777772e6578616d706c652e636f6d "
            "c10c2f73616d706c652f70617468"
        )
        block = hx("0381 10 11")
        with Decoder() as decoder:
            with self.assertRaises(StreamBlocked):
                decoder.feed_header(4, block)
            self.assertEqual(decoder.pending_count, 1)
            ready = decoder.feed_encoder(encoder)
            self.assertEqual(ready, [4])
            control, fields = decoder.resume_header(4)
            self.assertEqual(control, bytes.fromhex("84"))
            self.assertEqual(fields[0], (b":authority", b"www.example.com"))
            self.assertEqual(decoder.pending_count, 0)

        with Decoder() as canceled:
            with self.assertRaises(StreamBlocked):
                canceled.feed_header(8, block)
            self.assertEqual(canceled.cancel_stream(8), bytes.fromhex("48"))
            self.assertEqual(canceled.pending_count, 0)

        with Decoder() as isolated:
            self.assertEqual(isolated.insert_count, 0)
            self.assertEqual(isolated.dynamic_table_size, 0)
            with self.assertRaises(StreamBlocked):
                isolated.feed_header(8, block)
            self.assertEqual(isolated.cancel_stream(8), bytes.fromhex("48"))

    def test_byte_chunked_encoder_stream(self):
        encoder = hx(
            "3fbd01 "
            "c00f7777772e6578616d706c652e636f6d "
            "c10c2f73616d706c652f70617468"
        )
        block = hx("0381 10 11")
        with Decoder() as decoder:
            for byte in encoder:
                decoder.feed_encoder(bytes([byte]))
            self.assertEqual(decoder.insert_count, 2)
            _, fields = decoder.feed_header(4, block)
            self.assertEqual(fields[1], (b":path", b"/sample/path"))

    def test_empty_field_name_is_error(self):
        with Decoder() as decoder:
            with self.assertRaises(DecompressionFailed) as context:
                decoder.feed_header(4, hx("0000 2000"))
            self.assertIn("empty_field_name", str(context.exception))

    def test_invalid_static_index_is_error(self):
        with Decoder() as decoder:
            with self.assertRaises(DecompressionFailed) as context:
                decoder.feed_header(4, bytes([0x00, 0x00, 0xFF, 0x24]))
            self.assertIn("invalid_static_index", str(context.exception))

    def test_capacity_limit_is_encoder_error(self):
        with Decoder(max_table_capacity=128) as decoder:
            from qpack_decoder import EncoderStreamError

            with self.assertRaises(EncoderStreamError) as context:
                decoder.feed_encoder(bytes.fromhex("3fe101"))  # 220
            self.assertIn("capacity_exceeds_limit", str(context.exception))

    def test_many_blocked_streams_cancel_within_memory_budget(self):
        block = hx("0381 10 11")
        with Decoder(max_table_capacity=4096, blocked_streams=128) as decoder:
            for stream_id in range(100, 200):
                with self.assertRaises(StreamBlocked):
                    decoder.feed_header(stream_id, block)

            self.assertEqual(decoder.pending_count, 100)
            self.assertLess(decoder.memory_peak_bytes, 24 * 1024)

            for stream_id in range(100, 200):
                control = decoder.cancel_stream(stream_id)
                self.assertTrue(control)

            self.assertEqual(decoder.pending_count, 0)
            self.assertLess(decoder.memory_peak_bytes, 24 * 1024)

            encoder = hx(
                "3fbd01 "
                "c00f7777772e6578616d706c652e636f6d "
                "c10c2f73616d706c652f70617468"
            )
            decoder.feed_encoder(encoder)
            for stream_id in range(200, 230):
                control, fields = decoder.feed_header(stream_id, block)
                self.assertTrue(control)
                self.assertEqual(fields[0], (b":authority", b"www.example.com"))


if __name__ == "__main__":
    unittest.main()
