"""Optional ctypes binding for the C++17 ranking kernel.

The pure-Python implementation in :mod:`ranking_metrics.core` remains the
readable reference and fallback. The native kernel uses the same canonical
order and metric formulas.
"""

from __future__ import annotations

import ctypes
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Iterable

from .core import RankingConfig, RankingMetricError, normalize_record

ROOT_DIR = Path(__file__).resolve().parents[1]
LIBRARY_PATH = ROOT_DIR / "build" / "libranking_native.so"


class RankingRecordC(ctypes.Structure):
    _fields_ = [
        ("user_kind", ctypes.c_int32),
        ("user_num", ctypes.c_int64),
        ("user_bytes", ctypes.c_char_p),
        ("user_len", ctypes.c_int32),
        ("candidate_kind", ctypes.c_int32),
        ("candidate_num", ctypes.c_int64),
        ("candidate_bytes", ctypes.c_char_p),
        ("candidate_len", ctypes.c_int32),
        ("score", ctypes.c_double),
        ("relevance", ctypes.c_double),
        ("has_relevance", ctypes.c_uint8),
    ]


def build_native_library() -> Path:
    """Build the native library with the repository's ``build.sh``."""
    result = subprocess.run(
        ["bash", str(ROOT_DIR / "build.sh")],
        cwd=ROOT_DIR,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RankingMetricError(
            f"native build failed ({result.returncode}):\n{result.stdout}\n{result.stderr}"
        )
    if not LIBRARY_PATH.exists():
        raise RankingMetricError(f"native library was not produced: {LIBRARY_PATH}")
    return LIBRARY_PATH


def load_native_library(path: Path | str | None = None) -> ctypes.CDLL:
    library_path = Path(path) if path is not None else LIBRARY_PATH
    if not library_path.exists() and path is None:
        build_native_library()
    if not library_path.exists():
        raise RankingMetricError(f"native library does not exist: {library_path}")

    library = ctypes.CDLL(str(library_path))
    library.ranking_engine_new.restype = ctypes.c_void_p
    library.ranking_engine_new.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    library.ranking_engine_free.argtypes = [ctypes.c_void_p]
    library.ranking_engine_update.restype = ctypes.c_int64
    library.ranking_engine_update.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(RankingRecordC),
        ctypes.c_int64,
    ]
    library.ranking_engine_declare_user.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_char_p,
        ctypes.c_int32,
    ]
    library.ranking_engine_finalize_json.restype = ctypes.c_void_p
    library.ranking_engine_finalize_json.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.ranking_free_string.argtypes = [ctypes.c_void_p]
    library.ranking_engine_user_count.restype = ctypes.c_int64
    library.ranking_engine_user_count.argtypes = [ctypes.c_void_p]
    library.ranking_engine_candidate_count.restype = ctypes.c_int64
    library.ranking_engine_candidate_count.argtypes = [ctypes.c_void_p]
    return library


def _encode_identity(value: Any, prefix: str, record: RankingRecordC, keepalive: list[bytes]) -> None:
    if isinstance(value, bool):
        setattr(record, f"{prefix}_kind", 0)
        setattr(record, f"{prefix}_num", int(value))
        return
    if isinstance(value, int):
        if -(2**63) <= value < 2**63:
            setattr(record, f"{prefix}_kind", 0)
            setattr(record, f"{prefix}_num", value)
            return
        encoded = str(value).encode("utf-8")
    elif isinstance(value, str):
        encoded = value.encode("utf-8")
    elif isinstance(value, bytes):
        encoded = value
    else:
        encoded = str(value).encode("utf-8")

    keepalive.append(encoded)
    setattr(record, f"{prefix}_kind", 1)
    setattr(record, f"{prefix}_num", 0)
    setattr(record, f"{prefix}_bytes", encoded)
    setattr(record, f"{prefix}_len", len(encoded))


class NativeRankingAggregator:
    """ctypes-backed aggregator with the same record normalization contract."""

    def __init__(
        self,
        config: RankingConfig | None = None,
        library: ctypes.CDLL | None = None,
        library_path: Path | str | None = None,
    ) -> None:
        self.config = config or RankingConfig()
        if self.config.duplicate_conflict != "ignore":
            raise RankingMetricError(
                "The native binding currently implements the default ignore-conflict policy"
            )
        self.library = library or load_native_library(library_path)
        k = -1 if self.config.k is None else self.config.k
        gain_policy = 0 if self.config.gain_policy == "exponential" else 1
        empty_policy = 0 if self.config.empty_user_policy == "include_zero" else 1
        self.handle = self.library.ranking_engine_new(
            k,
            gain_policy,
            empty_policy,
            0,
        )
        if not self.handle:
            raise RankingMetricError("failed to create native ranking engine")

    @property
    def user_count(self) -> int:
        return int(self.library.ranking_engine_user_count(self.handle))

    @property
    def unique_candidate_count(self) -> int:
        return int(self.library.ranking_engine_candidate_count(self.handle))

    def declare_user(self, user_id: Any) -> "NativeRankingAggregator":
        keepalive: list[bytes] = []
        record = RankingRecordC()
        _encode_identity(user_id, "user", record, keepalive)
        self.library.ranking_engine_declare_user(
            self.handle,
            record.user_kind,
            record.user_num,
            record.user_bytes,
            record.user_len,
        )
        return self

    def add_record(self, record: Any) -> "NativeRankingAggregator":
        return self.add_many([record])

    def add_many(self, records: Iterable[Any]) -> "NativeRankingAggregator":
        normalized = [normalize_record(record) for record in records]
        batch = (RankingRecordC * len(normalized))()
        keepalive: list[bytes] = []

        for index, (user_id, candidate_id, score, relevance) in enumerate(normalized):
            record = batch[index]
            _encode_identity(user_id, "user", record, keepalive)
            _encode_identity(candidate_id, "candidate", record, keepalive)
            record.score = score
            if relevance is None:
                record.relevance = 0.0
                record.has_relevance = 0
            else:
                record.relevance = relevance
                record.has_relevance = 1

        result = self.library.ranking_engine_update(self.handle, batch, len(normalized))
        if result != len(normalized):
            raise RankingMetricError(f"native update failed: returned {result}")
        return self

    add_shard = add_many

    def finalize(self) -> dict[str, Any]:
        pointer = self.library.ranking_engine_finalize_json(self.handle, 0)
        if not pointer:
            raise RankingMetricError("native finalization failed")
        try:
            raw_json = ctypes.string_at(pointer).decode("utf-8")
        finally:
            self.library.ranking_free_string(pointer)

        report = json.loads(raw_json)
        metrics_by_user: dict[str, dict[str, Any]] = {}
        ndcg_values: list[float] = []
        hit_values: list[float] = []
        for metric in report.pop("user_metrics"):
            user_id = metric.pop("user_id")
            key = str(user_id)
            metrics_by_user[key] = metric
            if metric.get("effective") and metric.get("ndcg") is not None:
                ndcg_values.append(float(metric["ndcg"]))
            if metric.get("effective") and metric.get("hit_rate") is not None:
                hit_values.append(float(metric["hit_rate"]))

        report["user_metrics"] = metrics_by_user
        report["mean_ndcg"] = math.fsum(ndcg_values) / len(ndcg_values) if ndcg_values else None
        report["mean_hit_rate"] = math.fsum(hit_values) / len(hit_values) if hit_values else None
        report["backend"] = "cpp17-ctypes"
        return report

    def close(self) -> None:
        if self.handle:
            self.library.ranking_engine_free(self.handle)
            self.handle = None

    def __enter__(self) -> "NativeRankingAggregator":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
