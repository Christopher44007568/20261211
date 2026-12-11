"""Parsing of scalar and structured evidence records."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Hashable

from .errors import InvalidEvidenceError


_LLR_KEYS = (
    "log_lr",
    "log_likelihood_ratio",
    "log_likelihood_ratio_delta",
    "llr",
    "evidence_log_odds",
    "log_evidence_ratio",
)
_ID_KEYS = ("evidence_id", "evidenceId", "evidence", "id", "eid", "event_id")
_MISSING_KEYS = ("missing", "is_missing")


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    """A normalized evidence update."""

    log_likelihood_ratio: float
    evidence_id: Hashable | None = None
    missing: bool = False


def _as_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        result = float(value)
    elif isinstance(value, (int, float, Decimal)):
        result = float(value)
    elif isinstance(value, str):
        try:
            result = float(value.strip())
        except ValueError as exc:
            raise InvalidEvidenceError(f"{field_name} is not numeric: {value!r}") from exc
    else:
        raise InvalidEvidenceError(f"{field_name} has unsupported type {type(value).__name__}")
    if math.isnan(result):
        raise InvalidEvidenceError(f"{field_name} must not be NaN")
    return result


def _llr_from_pair(h0: Any, h1: Any, *, log_values: bool) -> float:
    if log_values:
        log_h0 = _as_float(h0, "log_likelihood_h0")
        log_h1 = _as_float(h1, "log_likelihood_h1")
        if not math.isfinite(log_h0) or not math.isfinite(log_h1):
            raise InvalidEvidenceError("log likelihoods must be finite")
        return log_h1 - log_h0

    likelihood_h0 = _as_float(h0, "likelihood_h0")
    likelihood_h1 = _as_float(h1, "likelihood_h1")
    if likelihood_h0 < 0.0 or likelihood_h1 < 0.0:
        raise InvalidEvidenceError("likelihoods must be non-negative")
    if math.isinf(likelihood_h0) and math.isinf(likelihood_h1):
        raise InvalidEvidenceError("both likelihoods cannot be infinite")
    if likelihood_h0 == 0.0 and likelihood_h1 == 0.0:
        raise InvalidEvidenceError("both likelihoods are zero")
    if likelihood_h0 == 0.0:
        return math.inf
    if likelihood_h1 == 0.0:
        return -math.inf
    return math.log(likelihood_h1) - math.log(likelihood_h0)


def _mapping_value(record: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in record:
            return record[key]
    lowered = {str(key).lower(): value for key, value in record.items()}
    for key in keys:
        lowered_key = key.lower()
        if lowered_key in lowered:
            return lowered[lowered_key]
    return None


def _pair_from_value(value: Any, field_name: str) -> list[Any]:
    if isinstance(value, Mapping):
        lowered = {str(key).lower(): item for key, item in value.items()}
        pair = [
            lowered.get("h0", value.get(0)),
            lowered.get("h1", value.get(1)),
        ]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        pair = list(value)
    else:
        raise InvalidEvidenceError(f"{field_name} must be a two-item sequence")
    if len(pair) != 2 or pair[0] is None or pair[1] is None:
        raise InvalidEvidenceError(f"{field_name} must contain H0 and H1")
    return pair


def _mapping_evidence(record: Mapping[str, Any]) -> tuple[float, Hashable | None, bool]:
    evidence_id = _mapping_value(record, _ID_KEYS)
    if isinstance(evidence_id, str):
        evidence_id = evidence_id.strip() or None
    if evidence_id is not None:
        try:
            hash(evidence_id)
        except TypeError as exc:
            raise InvalidEvidenceError("evidence_id must be hashable") from exc

    missing_flag = _mapping_value(record, _MISSING_KEYS)
    if missing_flag is True:
        return 0.0, evidence_id, True
    if (
        isinstance(missing_flag, (int, float))
        and not isinstance(missing_flag, bool)
        and missing_flag == 1
    ):
        return 0.0, evidence_id, True
    if isinstance(missing_flag, str) and missing_flag.strip().lower() in {
        "true", "1", "yes", "missing", "absent", "unobserved",
    }:
        return 0.0, evidence_id, True
    observed = _mapping_value(record, ("observed", "has_observation"))
    if (
        observed is False
        or (isinstance(observed, (int, float)) and not isinstance(observed, bool) and observed == 0)
        or (
            isinstance(observed, str)
            and observed.strip().lower() in {"false", "0", "no", "missing", "unobserved"}
        )
    ):
        return 0.0, evidence_id, True

    llr_value = _mapping_value(record, _LLR_KEYS)
    if llr_value is not None:
        llr = _as_float(llr_value, "log_likelihood_ratio")
        if not math.isfinite(llr) and llr not in (math.inf, -math.inf):
            raise InvalidEvidenceError("log-likelihood ratio must be finite or infinite")
        return llr, evidence_id, False

    log_likelihoods = _mapping_value(record, ("log_likelihoods", "log_likelihood", "logp"))
    if log_likelihoods is not None:
        pair = _pair_from_value(log_likelihoods, "log_likelihoods")
        return _llr_from_pair(pair[0], pair[1], log_values=True), evidence_id, False

    likelihoods = _mapping_value(record, ("likelihoods", "likelihood", "evidence_likelihoods"))
    if likelihoods is not None:
        pair = _pair_from_value(likelihoods, "likelihoods")
        return _llr_from_pair(pair[0], pair[1], log_values=False), evidence_id, False

    raise InvalidEvidenceError("mapping record has no supported evidence field")


def parse_evidence(record: Any) -> tuple[float, Hashable | None, bool]:
    """Normalize one record to ``(llr, evidence_id, is_missing)``."""
    if record is None:
        return 0.0, None, True
    if isinstance(record, EvidenceRecord):
        llr = _as_float(record.log_likelihood_ratio, "log_likelihood_ratio")
        return llr, record.evidence_id, record.missing
    if isinstance(record, Mapping):
        return _mapping_evidence(record)

    if isinstance(record, (int, float, Decimal)) and not isinstance(record, bool):
        llr = _as_float(record, "log_likelihood_ratio")
        return llr, None, False
    if isinstance(record, str):
        return _as_float(record, "log_likelihood_ratio"), None, False

    if isinstance(record, Sequence) and not isinstance(record, (bytes, bytearray)):
        items = list(record)
        if len(items) == 1:
            return parse_evidence(items[0])
        if len(items) == 2 and all(
            isinstance(item, (int, float, Decimal)) and not isinstance(item, bool)
            for item in items
        ):
            return _llr_from_pair(items[0], items[1], log_values=True), None, False
        raise InvalidEvidenceError(
            "sequence evidence must be one scalar LLR or a "
            "(log_likelihood_h0, log_likelihood_h1) pair"
        )

    log_lr = getattr(record, "log_likelihood_ratio", None)
    if log_lr is None:
        log_lr = getattr(record, "log_lr", None)
    if log_lr is not None:
        evidence_id = getattr(record, "evidence_id", None)
        missing = bool(getattr(record, "missing", False))
        return _as_float(log_lr, "log_likelihood_ratio"), evidence_id, missing

    raise InvalidEvidenceError(f"unsupported evidence record type {type(record).__name__}")
