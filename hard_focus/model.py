"""Data models for deterministic hard-example focused training."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence


@dataclass(frozen=True, slots=True)
class FocusConfig:
    """Configuration for class-balanced focal training.

    ``alpha_beta`` is the beta parameter of the effective-number class
    reweighting formula.  ``focal_gamma`` is the gamma parameter of focal
    loss.  ``deduplicate`` keeps the first record for each repeated case id.
    """

    alpha_beta: float = 0.999
    focal_gamma: float = 2.0
    deduplicate: bool = True

    def validate(self) -> None:
        if not 0.0 <= self.alpha_beta < 1.0:
            raise ValueError("alpha_beta must satisfy 0.0 <= alpha_beta < 1.0")
        if self.focal_gamma < 0.0:
            raise ValueError("focal_gamma must be non-negative")


@dataclass(frozen=True, slots=True)
class FocusCase:
    """One supervised multiclass case.

    Logits follow the class id order supplied to an evaluator.  Optional
    sample weights multiply the focal contribution but do not alter class
    frequency statistics.
    """

    case_id: str
    label: int
    logits: tuple[float, ...]
    sample_weight: float = 1.0
    node_id: str | None = None

    @classmethod
    def from_mapping(cls, record: Mapping[str, object]) -> "FocusCase":
        aliases = {
            "case_id": ("case_id", "id", "example_id", "sample_id"),
            "label": ("label", "y", "target", "class_id"),
            "logits": ("logits", "scores", "logit"),
            "sample_weight": ("sample_weight", "weight", "w"),
            "node_id": ("node_id", "node", "worker", "shard"),
        }
        values: dict[str, object] = {}
        for field_name, names in aliases.items():
            for name in names:
                if name in record:
                    values[field_name] = record[name]
                    break

        try:
            case_id = str(values["case_id"])
            label = int(values["label"])  # type: ignore[arg-type]
            logits = tuple(float(value) for value in values["logits"])  # type: ignore[arg-type]
            sample_weight = float(values.get("sample_weight", 1.0))  # type: ignore[arg-type]
        except KeyError as exc:
            raise ValueError(f"missing required field {exc.args[0]!r}") from exc
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid focus case record: {record!r}") from exc

        node_id = values.get("node_id")
        return cls(
            case_id=case_id,
            label=label,
            logits=logits,
            sample_weight=sample_weight,
            node_id=None if node_id is None else str(node_id),
        )

    def validate(self, class_count: int) -> None:
        if not self.case_id:
            raise ValueError("case_id must be non-empty")
        if not 0 <= self.label < class_count:
            raise ValueError(f"label {self.label} is outside [0, {class_count})")
        if len(self.logits) != class_count:
            raise ValueError(
                f"case {self.case_id!r} has {len(self.logits)} logits, "
                f"expected {class_count}"
            )
        if not all(
            value == value and value not in (float("inf"), float("-inf"))
            for value in self.logits
        ):
            raise ValueError(f"case {self.case_id!r} contains a non-finite logit")
        if self.sample_weight < 0.0 or self.sample_weight != self.sample_weight:
            raise ValueError(f"case {self.case_id!r} has an invalid sample weight")


@dataclass(frozen=True, slots=True)
class ClassStat:
    class_id: int
    unique_cases: int
    effective_number: float
    alpha: float | None
    empty: bool


@dataclass(frozen=True, slots=True)
class CaseContribution:
    case_id: str
    node_id: str | None
    label: int
    true_probability: float
    hard_weight: float
    class_alpha: float
    effective_weight: float
    loss: float
    gradient: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class FocusReport:
    objective: float
    total_base_weight: float
    total_effective_weight: float
    unique_cases: int
    duplicate_cases: int
    class_stats: tuple[ClassStat, ...]
    class_objectives: tuple[float, ...]
    class_gradients: tuple[tuple[float, ...], ...]
    contributions: tuple[CaseContribution, ...] = field(default_factory=tuple)

    def to_jsonable(self) -> dict[str, object]:
        return {
            "objective": self.objective,
            "total_base_weight": self.total_base_weight,
            "total_effective_weight": self.total_effective_weight,
            "unique_cases": self.unique_cases,
            "duplicate_cases": self.duplicate_cases,
            "class_stats": [
                {
                    "class_id": stat.class_id,
                    "unique_cases": stat.unique_cases,
                    "effective_number": stat.effective_number,
                    "alpha": stat.alpha,
                    "empty": stat.empty,
                }
                for stat in self.class_stats
            ],
            "class_objectives": list(self.class_objectives),
            "class_gradients": [list(values) for values in self.class_gradients],
            "contributions": [
                {
                    "case_id": item.case_id,
                    "node_id": item.node_id,
                    "label": item.label,
                    "true_probability": item.true_probability,
                    "hard_weight": item.hard_weight,
                    "class_alpha": item.class_alpha,
                    "effective_weight": item.effective_weight,
                    "loss": item.loss,
                    "gradient": list(item.gradient),
                }
                for item in self.contributions
            ],
        }


def coerce_cases(records: Sequence[FocusCase | Mapping[str, object]]) -> tuple[FocusCase, ...]:
    cases: list[FocusCase] = []
    for record in records:
        if isinstance(record, FocusCase):
            cases.append(record)
        else:
            cases.append(FocusCase.from_mapping(record))
    return tuple(cases)
