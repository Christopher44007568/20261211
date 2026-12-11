"""Input normalization for grouped binary classification records."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .errors import InvalidLabelError, MissingGroupError

GROUP_ALIASES = (
    "group", "group_id", "group_name", "protected", "protected_group",
    "sensitive_group", "attribute", "群组", "群体", "分组", "组别", "组",
)
ACTUAL_ALIASES = (
    "y", "y_true", "actual", "actual_label", "true_label", "target",
    "label", "truth", "真实类别", "真实标签", "实际标签", "标签",
)
PREDICTION_ALIASES = (
    "y_pred", "yhat", "pred", "prediction", "predicted",
    "predicted_label", "预测", "预测类别", "预测标签",
)
WEIGHT_ALIASES = (
    "weight", "w", "sample_weight", "count", "权重", "计权", "计数",
)

def is_missing_scalar(value: Any) -> bool:
    """Return whether a scalar represents an explicitly missing value."""
    return value is None or value == "" or value != value


def normalize_group(value: Any) -> Any:
    """Validate a group label while preserving its value and hashable type."""
    if is_missing_scalar(value):
        raise MissingGroupError(
            "group label is missing and must not be merged into another group"
        )
    try:
        hash(value)
    except TypeError as exc:
        raise MissingGroupError(
            f"group label must be hashable, got {type(value).__name__}"
        ) from exc
    return value


def coerce_binary(value: Any, field: str) -> int:
    """Convert a binary label to an integer without coercing missing values."""
    if is_missing_scalar(value):
        raise InvalidLabelError(f"{field} is missing and must be an explicit 0 or 1")
    if isinstance(value, bool):
        raise InvalidLabelError(f"{field} must be numeric 0 or 1, got boolean {value!r}")
    if isinstance(value, int):
        if value in (0, 1):
            return value
    elif isinstance(value, float) and value in (0.0, 1.0):
        return int(value)
    raise InvalidLabelError(f"{field} must be 0 or 1, got {value!r}")


def coerce_weight(value: Any) -> int:
    """Validate a per-record weight while rejecting duplicate-weighted input."""
    if is_missing_scalar(value):
        raise InvalidLabelError("weight is missing")
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
        raise InvalidLabelError(f"weight must be a non-negative integer, got {value!r}")
    return value


def normalized_header(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def find_field(
    row: Mapping[Any, Any], aliases: tuple[str, ...], override: str | None = None
) -> Any:
    if override is not None:
        target = normalized_header(override)
        for key in row:
            if normalized_header(key) == target:
                return key

    wanted = {normalized_header(alias) for alias in aliases}
    for key in row:
        if normalized_header(key) in wanted:
            return key
    return None


def resolve_mapping_fields(
    row: Mapping[Any, Any], columns: dict[str, str] | None = None
) -> dict[str, Any]:
    columns = columns or {}
    fields = {
        "group": find_field(row, GROUP_ALIASES, columns.get("group")),
        "actual": find_field(row, ACTUAL_ALIASES, columns.get("actual")),
        "prediction": find_field(row, PREDICTION_ALIASES, columns.get("prediction")),
        "weight": find_field(row, WEIGHT_ALIASES, columns.get("weight")),
    }
    if fields["group"] is None or fields["actual"] is None or fields["prediction"] is None:
        raise InvalidLabelError(
            "mapping records require group, actual-label and prediction-label fields"
        )
    return fields

