"""Independent high-precision centralized reference implementation."""

from __future__ import annotations

from decimal import Decimal, getcontext
from typing import Sequence

from .model import ClassStat, FocusCase, FocusConfig, FocusReport

getcontext().prec = 70


def _decimal_vector(values: Sequence[float]) -> tuple[Decimal, ...]:
    return tuple(Decimal(str(value)) for value in values)


def _softmax(logits: tuple[Decimal, ...]) -> tuple[Decimal, ...]:
    largest = max(logits)
    exponents = tuple((value - largest).exp() for value in logits)
    denominator = sum(exponents, Decimal(0))
    return tuple(value / denominator for value in exponents)


def _ln(value: Decimal) -> Decimal:
    return value.ln()


def centralized_reference(
    cases: Sequence[FocusCase],
    class_count: int,
    config: FocusConfig,
    *,
    include_contributions: bool = True,
) -> FocusReport:
    """Compute the exact centralized contract using Decimal arithmetic.

    The result deliberately uses one global denominator.  Callers split the
    same unique case set into chunks or reorder it and then compare against
    this report.
    """

    config.validate()
    for case in cases:
        case.validate(class_count)

    seen: set[str] = set()
    unique: list[FocusCase] = []
    duplicate_cases = 0
    for case in cases:
        if config.deduplicate and case.case_id in seen:
            duplicate_cases += 1
            continue
        if config.deduplicate:
            seen.add(case.case_id)
        unique.append(case)

    beta = Decimal(str(config.alpha_beta))
    gamma = Decimal(str(config.focal_gamma))
    counts = [0 for _ in range(class_count)]
    for case in unique:
        counts[case.label] += 1

    class_stats: list[ClassStat] = []
    alphas: list[Decimal | None] = []
    for class_id, count in enumerate(counts):
        if count == 0:
            class_stats.append(
                ClassStat(
                    class_id=class_id,
                    unique_cases=0,
                    effective_number=0.0,
                    alpha=None,
                    empty=True,
                )
            )
            alphas.append(None)
            continue

        effective = (Decimal(1) - beta ** count) / (Decimal(1) - beta)
        alpha = Decimal(1) / effective
        class_stats.append(
            ClassStat(
                class_id=class_id,
                unique_cases=count,
                effective_number=float(effective),
                alpha=float(alpha),
                empty=False,
            )
        )
        alphas.append(alpha)

    total_base = Decimal(0)
    total_effective = Decimal(0)
    objective_terms: list[Decimal] = []
    class_objectives = [Decimal(0) for _ in range(class_count)]
    class_gradients = [[Decimal(0) for _ in range(class_count)] for _ in range(class_count)]
    json_contributions = []

    for case in unique:
        logits = _decimal_vector(case.logits)
        probabilities = _softmax(logits)
        true_probability = probabilities[case.label]
        sample_weight = Decimal(str(case.sample_weight))
        alpha = alphas[case.label]
        assert alpha is not None

        if gamma == 0:
            hard_weight = Decimal(1)
        else:
            hard_weight = (Decimal(1) - true_probability) ** gamma
        effective_weight = sample_weight * alpha * hard_weight
        cross_entropy = -_ln(true_probability)
        loss = effective_weight * cross_entropy

        total_base += sample_weight
        total_effective += effective_weight
        objective_terms.append(loss)
        class_objectives[case.label] += loss

        one_minus_p = Decimal(1) - true_probability
        if hard_weight == 0 or one_minus_p == 0:
            decimal_gradients = tuple(Decimal(0) for _ in probabilities)
        else:
            focal_factor = (
                gamma * true_probability * _ln(true_probability) / one_minus_p
                - Decimal(1)
            )
            decimal_gradients = tuple(
                effective_weight
                * (
                    (Decimal(1) if class_id == case.label else Decimal(0))
                    - probability
                )
                * focal_factor
                for class_id, probability in enumerate(probabilities)
            )
        for class_id, probability in enumerate(probabilities):
            gradient = decimal_gradients[class_id]
            class_gradients[case.label][class_id] += gradient

        if include_contributions:
            json_contributions.append(
                {
                    "case_id": case.case_id,
                    "node_id": case.node_id,
                    "label": case.label,
                    "true_probability": float(true_probability),
                    "hard_weight": float(hard_weight),
                    "class_alpha": float(alpha),
                    "effective_weight": float(effective_weight),
                    "loss": float(loss),
                    "gradient": tuple(float(value) for value in decimal_gradients),
                }
            )

    if total_base == 0:
        objective = Decimal(0)
        normalized_class_objectives = [Decimal(0) for _ in range(class_count)]
        normalized_class_gradients = [
            tuple(Decimal(0) for _ in range(class_count)) for _ in range(class_count)
        ]
    else:
        objective = sum(objective_terms, Decimal(0)) / total_base
        normalized_class_objectives = [value / total_base for value in class_objectives]
        normalized_class_gradients = [
            tuple(value / total_base for value in row) for row in class_gradients
        ]

    from .model import CaseContribution

    contributions = tuple(
        CaseContribution(
            case_id=item["case_id"],
            node_id=item["node_id"],
            label=item["label"],
            true_probability=item["true_probability"],
            hard_weight=item["hard_weight"],
            class_alpha=item["class_alpha"],
            effective_weight=item["effective_weight"],
            loss=item["loss"],
            gradient=item["gradient"],
        )
        for item in json_contributions
    )

    return FocusReport(
        objective=float(objective),
        total_base_weight=float(total_base),
        total_effective_weight=float(total_effective),
        unique_cases=len(unique),
        duplicate_cases=duplicate_cases,
        class_stats=tuple(class_stats),
        class_objectives=tuple(float(value) for value in normalized_class_objectives),
        class_gradients=tuple(tuple(float(value) for value in row) for row in normalized_class_gradients),
        contributions=contributions if include_contributions else (),
    )
