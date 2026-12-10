"""Per-worker encoding session with bounded interval error correction."""

from __future__ import annotations
from array import array
from dataclasses import dataclass

from .framing import KIND_CORRECTION, KIND_QUANTIZED, encode_frame
from .quant import decode_vector, encode_vector

try:  # pragma: no cover - optional C hot kernel
    from .native import NATIVE_AVAILABLE, native_feedback
except Exception:  # pragma: no cover
    NATIVE_AVAILABLE = False
    native_feedback = None  # type: ignore[assignment]


class SmallValueLedger:
    """Compact bitset marking coordinates that contained a tiny nonzero value."""

    def __init__(self, length: int, tiny_threshold: float = 1.0e-5) -> None:
        self.length = int(length)
        self.tiny_threshold = float(tiny_threshold)
        self.bits = bytearray((self.length + 7) // 8)
        self.observations = 0
        self.marked_coordinates = 0

    def record(self, index: int, value: float) -> None:
        if value != 0.0 and abs(value) <= self.tiny_threshold:
            self.observations += 1
            byte_index = index >> 3
            bit = 1 << (index & 7)
            if not self.bits[byte_index] & bit:
                self.bits[byte_index] |= bit
                self.marked_coordinates += 1

    def serialized_bytes(self) -> int:
        return len(self.bits)


@dataclass
class CodecPacket:
    worker_id: int
    step: int
    main_frame: bytes
    decoded: array[float]
    correction_frame: bytes | None = None
    correction: array[float] | None = None
    main_bytes: int = 0
    correction_bytes: int = 0
    subquantum_count: int = 0
    tiny_observations: int = 0

    @property
    def wire_bytes(self) -> int:
        return self.main_bytes + self.correction_bytes

    @property
    def frame_count(self) -> int:
        return 1 + (1 if self.correction_frame is not None else 0)


class CodecSession:
    """Encode one contiguous worker shard over many training steps.

    Quantization errors are accumulated over ``reconcile_every`` steps and
    sent as an exact float64 correction.  The receiver applies the decoded
    quantized updates every step and applies the accumulated correction at
    the interval boundary.  In exact arithmetic the interval update then
    equals the lossless update.
    """

    def __init__(
        self,
        worker_id: int,
        length: int,
        *,
        reconcile_every: int = 15,
        block_size: int = 32,
        tiny_threshold: float = 1.0e-5,
    ) -> None:
        if length <= 0:
            raise ValueError("session length must be positive")
        if reconcile_every <= 0:
            raise ValueError("reconcile_every must be positive")
        self.worker_id = int(worker_id)
        self.length = int(length)
        self.reconcile_every = int(reconcile_every)
        self.block_size = int(block_size)
        self.pending_error = array("d", [0.0]) * self.length
        self.ledger = SmallValueLedger(self.length, tiny_threshold)
        self.step = 0
        self.total_main_bytes = 0
        self.total_correction_bytes = 0
        self.total_subquantum = 0
        self.reconciliation_count = 0

    def encode_step(
        self,
        gradient: array[float] | list[float],
        step: int | None = None,
    ) -> CodecPacket:
        if len(gradient) != self.length:
            raise ValueError(
                f"gradient length {len(gradient)} does not match session {self.length}"
            )
        current_step = self.step + 1 if step is None else int(step)
        if current_step <= self.step:
            raise ValueError(f"steps must advance: {self.step} -> {current_step}")

        payload = encode_vector(gradient, block_size=self.block_size)
        main_frame = encode_frame(
            self.worker_id,
            current_step,
            KIND_QUANTIZED,
            payload,
            seq=current_step * 16 + self.worker_id,
        )
        decoded = decode_vector(payload, self.length, block_size=self.block_size)

        if (
            NATIVE_AVAILABLE
            and native_feedback is not None
            and isinstance(gradient, array)
            and gradient.typecode == "d"
        ):
            subquantum, tiny_packet_count, newly_marked = native_feedback(
                gradient,
                decoded,
                self.pending_error,
                self.ledger.bits,
                self.ledger.tiny_threshold,
            )
            self.ledger.observations += tiny_packet_count
            self.ledger.marked_coordinates += newly_marked
        else:
            subquantum = 0
            tiny_before = self.ledger.observations
            for index, raw_value in enumerate(gradient):
                reconstructed = decoded[index]
                self.pending_error[index] += float(raw_value) - reconstructed
                if raw_value != 0.0 and reconstructed == 0.0:
                    subquantum += 1
                self.ledger.record(index, float(raw_value))
            tiny_packet_count = self.ledger.observations - tiny_before

        correction_frame: bytes | None = None
        correction: array[float] | None = None
        correction_bytes = 0
        if current_step % self.reconcile_every == 0:
            correction = array("d", self.pending_error)
            correction_payload = correction.tobytes()
            correction_frame = encode_frame(
                self.worker_id,
                current_step,
                KIND_CORRECTION,
                correction_payload,
                seq=current_step * 16 + self.worker_id + 0x8000,
            )
            correction_bytes = len(correction_frame)
            self.pending_error = array("d", [0.0]) * self.length
            self.reconciliation_count += 1

        self.step = current_step
        self.total_main_bytes += len(main_frame)
        self.total_correction_bytes += correction_bytes
        self.total_subquantum += subquantum

        return CodecPacket(
            worker_id=self.worker_id,
            step=current_step,
            main_frame=main_frame,
            decoded=decoded,
            correction_frame=correction_frame,
            correction=correction,
            main_bytes=len(main_frame),
            correction_bytes=correction_bytes,
            subquantum_count=subquantum,
            tiny_observations=tiny_packet_count,
        )

    def persistent_state_bytes(self) -> int:
        """Compact saved codec state excluding transient error accumulators."""
        return self.ledger.serialized_bytes()
