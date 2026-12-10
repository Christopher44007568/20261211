#!/usr/bin/env python3
"""Run a small 30-step compressed worker chain and print key measurements."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gradient_codec.framing import decode_frame
from gradient_codec.nodes import NodeGuard
from gradient_codec.quant import decode_vector
from gradient_codec.scenario import GradientScenario
from gradient_codec.session import CodecSession


def main() -> int:
    parameter_count = 4096
    worker_count = 4
    scenario = GradientScenario(
        seed=20261211,
        parameter_count=parameter_count,
        worker_count=worker_count,
    )
    sessions = [
        CodecSession(worker, parameter_count // worker_count, reconcile_every=15)
        for worker in range(worker_count)
    ]
    total_main_bytes = 0
    total_correction_bytes = 0

    for step in range(1, 301):
        gradient, _report = NodeGuard.sanitize(scenario.gradient(step))
        for worker, session in enumerate(sessions):
            start = worker * (parameter_count // worker_count)
            end = start + parameter_count // worker_count
            packet = session.encode_step(gradient[start:end], step)
            frame = decode_frame(packet.main_frame)
            decoded = decode_vector(frame.payload, end - start)
            assert len(decoded) == end - start
            total_main_bytes += packet.main_bytes
            total_correction_bytes += packet.correction_bytes

    raw_bytes = 300 * parameter_count * 8
    compressed_bytes = total_main_bytes + total_correction_bytes
    print(f"steps=300 parameters={parameter_count} workers={worker_count}")
    print(f"raw_float64_bytes={raw_bytes}")
    print(f"codec_wire_bytes={compressed_bytes}")
    print(f"payload_reduction={1 - compressed_bytes / raw_bytes:.4%}")
    print("The full 300-step contract is available with: python3 acceptance.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
