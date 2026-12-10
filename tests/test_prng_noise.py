import math
import unittest

from gradnoise.ledger import LedgerError, NoiseLedger
from gradnoise.noise import HeteroscedasticScale, NoiseInjector
from gradnoise.prng import GaussianStream, splitmix64, stream_key


class TestGaussianStream(unittest.TestCase):
    def test_splitmix_known_value(self):
        # Reference SplitMix64(0) constant guards the bit mixing contract.
        self.assertEqual(splitmix64(0), 0xE220A8397B1DCDAF)

    def test_stream_keys_are_independent(self):
        keys = {stream_key(123, i) for i in range(16)}
        self.assertEqual(len(keys), 16)
        self.assertEqual(stream_key(123, 4), stream_key(123, 4))

    def test_sequence_is_reproducible_across_instances(self):
        reference = GaussianStream(7, 3, block_size=32).take(500)
        again = GaussianStream(7, 3, block_size=32).take(500)
        self.assertEqual(reference, again)

    def test_resume_from_counter_matches_uninterrupted_stream(self):
        full = GaussianStream(7, 3, block_size=32).take(500)
        head = GaussianStream(7, 3, block_size=32)
        head.take(213)
        state = head.state()
        resumed = GaussianStream.from_state(state).take(287)
        self.assertEqual(resumed, full[213:])

    def test_resume_across_many_block_boundaries(self):
        stream = GaussianStream(9, 1, block_size=8)
        prefix = stream.take(100)
        state = stream.state()
        suffix_live = stream.take(200)
        suffix_resumed = GaussianStream.from_state(state).take(200)
        self.assertEqual(suffix_live, suffix_resumed)
        self.assertEqual(len(prefix), 100)

    def test_different_streams_diverge(self):
        a = GaussianStream(1, 0).take(50)
        b = GaussianStream(1, 1).take(50)
        c = GaussianStream(2, 0).take(50)
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, c)

    def test_distribution_moments(self):
        draws = GaussianStream(42, 0, block_size=128).take(60000)
        mean = sum(draws) / len(draws)
        variance = sum((d - mean) ** 2 for d in draws) / len(draws)
        self.assertLess(abs(mean), 0.02)
        self.assertLess(abs(math.sqrt(variance) - 1.0), 0.02)

    def test_seek_and_counter_monotonic(self):
        stream = GaussianStream(5, 2, block_size=16)
        stream.take(40)
        self.assertEqual(stream.counter, 40)
        stream.seek(40)
        self.assertEqual(stream.counter, 40)
        with self.assertRaises(ValueError):
            stream.seek(-1)


class TestNoiseInjection(unittest.TestCase):
    def _stream_pair(self):
        return GaussianStream(11, 0, block_size=16), GaussianStream(11, 0, block_size=16)

    def test_homoscedastic_injection_matches_explicit_draws(self):
        s1, s2 = self._stream_pair()
        gradient = [0.1, -0.2, 0.3, -0.4]
        expected = [g + 0.5 * d for g, d in zip(gradient, s1.take(4))]
        NoiseInjector(s2, 0.5).inject(gradient)
        self.assertEqual(gradient, expected)
        self.assertEqual(s1.counter, s2.counter)

    def test_zero_gradient_still_receives_full_noise(self):
        stream = GaussianStream(3, 0, block_size=8)
        zeros = [0.0] * 12
        before = stream.counter
        NoiseInjector(stream, 0.25).inject(zeros)
        # No entry is skipped: dimension draws consumed and every value changed.
        self.assertEqual(stream.counter - before, 12)
        self.assertTrue(all(z != 0.0 for z in zeros))
        reference = [0.25 * d for d in GaussianStream(3, 0, 8).take(12)]
        self.assertEqual(zeros, reference)

    def test_heteroscedastic_vector_and_callable_agree(self):
        scales = [0.05 * (i + 1) for i in range(10)]
        s1 = GaussianStream(8, 2, block_size=4)
        s2 = GaussianStream(8, 2, block_size=4)
        g1 = [0.0] * 10
        g2 = [0.0] * 10
        NoiseInjector(s1, HeteroscedasticScale(scales), chunk_size=4).inject(g1)
        NoiseInjector(
            s2, lambda coordinate: scales[coordinate], chunk_size=4
        ).inject(g2)
        self.assertEqual(g1, g2)

    def test_zero_scale_still_consumes_draw_and_keeps_alignment(self):
        scales = HeteroscedasticScale([0.0, 0.3, 0.0, 0.3])
        stream = GaussianStream(4, 1, block_size=4)
        gradient = [1.0, 1.0, 1.0, 1.0]
        NoiseInjector(stream, scales).inject(gradient)
        self.assertEqual(stream.counter, 4)
        self.assertEqual(gradient[0], 1.0)
        self.assertEqual(gradient[2], 1.0)
        self.assertNotEqual(gradient[1], 1.0)

    def test_invalid_scales_rejected(self):
        with self.assertRaises(ValueError):
            HeteroscedasticScale([0.1, -0.2])
        with self.assertRaises(ValueError):
            HeteroscedasticScale([0.1, float("nan")])

    def test_scale_at_reports_per_mode_values(self):
        constant = NoiseInjector(GaussianStream(1, 0), 0.4)
        self.assertEqual(constant.scale_at(99), 0.4)
        vector = NoiseInjector(
            GaussianStream(1, 0), HeteroscedasticScale([0.1, 0.2, 0.3])
        )
        self.assertEqual(vector.scale_at(2), 0.3)
        fn = NoiseInjector(GaussianStream(1, 0), lambda coordinate: coordinate * 0.1)
        self.assertEqual(fn.scale_at(4), 0.4)


class TestLedger(unittest.TestCase):
    def test_monotonic_high_water_and_replay_rejection(self):
        ledger = NoiseLedger(":memory:")
        ledger.consume(0, 5)
        ledger.consume(0, 9)
        self.assertEqual(ledger.high_water(0), 9)
        with self.assertRaises(LedgerError):
            ledger.consume(0, 9)
        with self.assertRaises(LedgerError):
            ledger.consume(0, 3)
        ledger.assert_resumable(0, 9)
        with self.assertRaises(LedgerError):
            ledger.assert_resumable(0, 8)

    def test_seed_counter_cannot_rewrite_divergent_mark(self):
        ledger = NoiseLedger(":memory:")
        ledger.seed_counter(1, 7)
        ledger.seed_counter(1, 7)
        with self.assertRaises(LedgerError):
            ledger.seed_counter(1, 6)


if __name__ == "__main__":
    unittest.main()
