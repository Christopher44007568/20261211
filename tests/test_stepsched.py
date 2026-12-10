import math
import time
import unittest

from stepsched import (
    STATE_KEYS,
    SchedulerError,
    StepScheduler,
    make_dataset,
    make_microbatch_plan,
    run_distributed,
    run_reference,
)

N_FEATURES = 6
N_SAMPLES = 250  # not divisible by common accumulation sizes on purpose


def lr_schedule(step: int) -> float:
    return 0.02 * (1.0 + math.cos(math.pi * min(step, 40) / 40.0)) / 2.0


def wd_schedule(step: int) -> float:
    return 0.1 if step % 3 == 0 else 0.0


def rel_err(a, b) -> float:
    return max(abs(x - y) / max(1.0, abs(y)) for x, y in zip(a, b))


def dynamic_size(worker: int, draw: int) -> int:
    # Dynamic per-worker micro-batch sizes, sometimes exceeding accumulation.
    return 1 + (worker * 7 + draw * 5 + (worker * draw) % 3) % 11


class TestInvariance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_dataset(N_SAMPLES, N_FEATURES, seed=3)

    def reference(self, accum):
        return run_reference(self.data, N_FEATURES, accum,
                             lr_schedule, wd_schedule)

    def check_matches(self, accum, workers):
        ref = self.reference(accum)
        plan = make_microbatch_plan(workers, dynamic_size)
        res, ckpt, finished = run_distributed(
            self.data, N_FEATURES, accum, lr_schedule, wd_schedule,
            n_workers=workers, microbatch_size=plan,
        )
        self.assertTrue(finished)
        self.assertEqual(res.updates, ref.updates, "update count mismatch")
        self.assertEqual(res.decay_events, ref.decay_events,
                         "decay trigger count mismatch")
        self.assertEqual(res.decay_steps, ref.decay_steps,
                         "decay trigger points mismatch")
        self.assertLess(rel_err(res.params, ref.params), 1e-6,
                        "final parameter mismatch")

    def test_workers_and_accumulation_invariance(self):
        for accum in (1, 4, 8, 16):
            for workers in (1, 2, 4, 8):
                with self.subTest(accum=accum, workers=workers):
                    self.check_matches(accum, workers)

    def test_trailing_partial_window_not_skipped(self):
        accum = 16
        ref = self.reference(accum)
        expected = math.ceil(N_SAMPLES / accum)
        self.assertEqual(ref.updates, expected)
        last = ref.events[-1]
        self.assertTrue(last.partial)
        self.assertEqual(last.window_samples, N_SAMPLES % accum)
        # The partial window is its own update, not merged into the previous.
        self.assertEqual(ref.events[-2].window_samples, accum)

    def test_microbatch_larger_than_window(self):
        accum = 4
        ref = self.reference(accum)
        plan = make_microbatch_plan(3, lambda w, d: 10)  # crosses windows
        res, _, finished = run_distributed(
            self.data, N_FEATURES, accum, lr_schedule, wd_schedule,
            n_workers=3, microbatch_size=plan,
        )
        self.assertTrue(finished)
        self.assertEqual(res.updates, ref.updates)
        self.assertEqual(res.decay_steps, ref.decay_steps)
        self.assertLess(rel_err(res.params, ref.params), 1e-6)


class TestResumeCancel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_dataset(N_SAMPLES, N_FEATURES, seed=3)

    def run_crash_resume(self, accum, workers, crash_at, restore_twice=False):
        plan = make_microbatch_plan(workers, dynamic_size)
        _, ckpt, finished = run_distributed(
            self.data, N_FEATURES, accum, lr_schedule, wd_schedule,
            n_workers=workers, microbatch_size=plan,
            crash_after_microbatches=crash_at,
        )
        self.assertFalse(finished)
        if restore_twice:
            # Restoring the same checkpoint again must not add a step.
            again = StepScheduler.restore(ckpt["sched"], accum,
                                          lr_schedule, wd_schedule,
                                          total_samples=N_SAMPLES)
            self.assertEqual(again.updates_done,
                             ckpt["sched"]["updates_done"])
            self.assertEqual(again.samples_seen,
                             ckpt["sched"]["samples_seen"])
        res2, _, finished2 = run_distributed(
            self.data, N_FEATURES, accum, lr_schedule, wd_schedule,
            n_workers=workers, microbatch_size=plan, checkpoint=ckpt,
        )
        self.assertTrue(finished2)
        return res2

    def test_resume_matches_uninterrupted(self):
        accum, workers = 8, 4
        uninterrupted, _, fin = run_distributed(
            self.data, N_FEATURES, accum, lr_schedule, wd_schedule,
            n_workers=workers,
            microbatch_size=make_microbatch_plan(workers, dynamic_size),
        )
        self.assertTrue(fin)
        for crash_at in (1, 3, 7, 13, 29):
            with self.subTest(crash_at=crash_at):
                res2 = self.run_crash_resume(accum, workers, crash_at,
                                             restore_twice=True)
                self.assertEqual(res2.updates, uninterrupted.updates,
                                 "resume took an extra/missing step")
                self.assertEqual(res2.decay_steps, uninterrupted.decay_steps)
                self.assertLess(rel_err(res2.params, uninterrupted.params),
                                1e-6)

    def test_replayed_microbatch_ignored(self):
        sched = StepScheduler(4, lr_schedule, wd_schedule, total_samples=16)
        sched.record_microbatch(0, 4)  # closes window 0
        segs, evs = sched.record_microbatch(0, 4)  # replay of id 0
        self.assertEqual((segs, evs), ([], []))
        self.assertEqual(sched.updates_done, 1)
        self.assertEqual(sched.samples_seen, 4)

    def test_cancel_stops_scheduling(self):
        sched = StepScheduler(4, lr_schedule, wd_schedule, total_samples=64)
        sched.record_microbatch(0, 4)
        sched.cancel()
        with self.assertRaises(SchedulerError):
            sched.record_microbatch(1, 4)
        with self.assertRaises(SchedulerError):
            sched.finalize()
        state = sched.checkpoint()
        self.assertEqual(state["updates_done"], 1)
        restored = StepScheduler.restore(state, 4, lr_schedule, wd_schedule)
        self.assertTrue(restored.cancelled)


class TestOverheadAndState(unittest.TestCase):
    def test_state_fixed_size_and_fast_restore(self):
        sched = StepScheduler(8, lr_schedule, wd_schedule,
                              total_samples=10 ** 9)
        for mb in range(5000):
            sched.record_microbatch(mb, 8)
        state = sched.checkpoint()
        self.assertEqual(tuple(state.keys()), STATE_KEYS)
        self.assertLess(len(repr(state)), 300, "state is not fixed-size")
        t0 = time.perf_counter()
        for _ in range(2000):
            StepScheduler.restore(state, 8, lr_schedule, wd_schedule,
                                  total_samples=10 ** 9)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5, "restore exceeds 500 ms budget")

    def test_scheduling_overhead_below_5_percent(self):
        from stepsched.trainer import LinearModel, _WindowAccumulator

        n_features = 64
        data = make_dataset(8000, n_features, seed=1)
        sched = StepScheduler(8, lr_schedule, wd_schedule,
                              total_samples=len(data))
        model = LinearModel(n_features)
        acc = _WindowAccumulator(model)
        sched_time = 0.0
        compute_time = 0.0
        i = mb = 0
        while i < len(data):
            take = min(64, len(data) - i)
            t0 = time.perf_counter()
            segments, evs = sched.record_microbatch(mb, take)
            sched_time += time.perf_counter() - t0
            t0 = time.perf_counter()
            cursor = i
            ev_iter = iter(evs)
            for seg in segments:
                for s in data[cursor:cursor + seg.count]:
                    acc.add_sample(s)
                cursor += seg.count
                if seg.closes_window:
                    acc.flush(next(ev_iter))
            compute_time += time.perf_counter() - t0
            i += take
            mb += 1
        self.assertGreater(compute_time, 0.0)
        self.assertLess(sched_time, 0.05 * compute_time,
                        f"scheduling overhead {sched_time:.6f}s exceeds 5% "
                        f"of step compute {compute_time:.6f}s")


if __name__ == "__main__":
    unittest.main()
