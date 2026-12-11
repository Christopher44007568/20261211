"""Float64 fused and chunked hard-focus training engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .model import CaseContribution, ClassStat, FocusCase, FocusConfig, FocusReport


@dataclass(frozen=True, slots=True)
class FocusPlan:
    class_count: int
    alphas: tuple[float | None, ...]
    total_base_weight: float


@dataclass(slots=True)
class FocusAccumulator:
    """Streaming accumulator normalized by a precomputed global scale."""

    plan: FocusPlan
    config: FocusConfig
    objective: float
    total_effective_weight: float
    class_objectives: list[float]
    class_gradients: list[list[float]]
    contributions: list[CaseContribution]
    keep_contributions: bool

    @classmethod
    def create(cls, plan: FocusPlan, config: FocusConfig, keep_contributions: bool) -> "FocusAccumulator":
        class_count = plan.class_count
        return cls(
            plan=plan,
            config=config,
            objective=0.0,
            total_effective_weight=0.0,
            class_objectives=[0.0 for _ in range(class_count)],
            class_gradients=[[0.0 for _ in range(class_count)] for _ in range(class_count)],
            contributions=[] if keep_contributions else [],
            keep_contributions=keep_contributions,
        )

    def add_case(self, case: FocusCase) -> None:
        loss, effective_weight, true_probability, gradient = evaluate_case_values(
            case, self.plan, self.config
        )
        self.objective += loss
        self.total_effective_weight += effective_weight
        self.class_objectives[case.label] += loss
        for class_id, value in enumerate(gradient):
            self.class_gradients[case.label][class_id] += value
        if self.keep_contributions:
            alpha = self.plan.alphas[case.label]
            assert alpha is not None
            hard_weight = (1.0 - true_probability) ** self.config.focal_gamma
            contribution = CaseContribution(
                case_id=case.case_id,
                node_id=case.node_id,
                label=case.label,
                true_probability=true_probability,
                hard_weight=hard_weight,
                class_alpha=alpha,
                effective_weight=effective_weight,
                loss=loss,
                gradient=gradient,
            )
            self.contributions.append(contribution)

    def add_case_fused(self, case: FocusCase) -> None:
        probabilities = softmax(case.logits)
        true_probability = probabilities[case.label]
        alpha = self.plan.alphas[case.label]
        assert alpha is not None
        hard_weight = (1.0 - true_probability) ** self.config.focal_gamma
        effective_weight = case.sample_weight * alpha * hard_weight
        loss = effective_weight * (-math.log(true_probability))

        self.objective += loss
        self.total_effective_weight += effective_weight
        self.class_objectives[case.label] += loss

        if hard_weight > 0.0 and true_probability < 1.0:
            focal_factor = (
                self.config.focal_gamma
                * true_probability
                * math.log(true_probability)
                / (1.0 - true_probability)
                - 1.0
            )
            base_factor = case.sample_weight * alpha * hard_weight
            gradient_row = self.class_gradients[case.label]
            for class_id, probability in enumerate(probabilities):
                indicator = 1.0 if class_id == case.label else 0.0
                gradient_row[class_id] += (
                    base_factor * (indicator - probability) * focal_factor
                )

    def add_many(self, cases: Iterable[FocusCase]) -> None:
        for case in cases:
            if self.keep_contributions:
                self.add_case(case)
            else:
                self.add_case_fused(case)

    def finish(self, unique_cases: int, duplicate_cases: int, class_stats: tuple[ClassStat, ...]) -> FocusReport:
        denominator = self.plan.total_base_weight
        if denominator == 0.0:
            class_objectives = [0.0 for _ in range(self.plan.class_count)]
            class_gradients = [
                [0.0 for _ in range(self.plan.class_count)]
                for _ in range(self.plan.class_count)
            ]
            objective = 0.0
        else:
            class_objectives = [item / denominator for item in self.class_objectives]
            class_gradients = [
                [item / denominator for item in row]
                for row in self.class_gradients
            ]
            objective = self.objective / denominator

        return FocusReport(
            objective=objective,
            total_base_weight=denominator,
            total_effective_weight=self.total_effective_weight,
            unique_cases=unique_cases,
            duplicate_cases=duplicate_cases,
            class_stats=class_stats,
            class_objectives=tuple(class_objectives),
            class_gradients=tuple(tuple(row) for row in class_gradients),
            contributions=tuple(self.contributions),
        )


def deduplicate(cases: Sequence[FocusCase], config: FocusConfig) -> tuple[tuple[FocusCase, ...], int]:
    if not config.deduplicate:
        return tuple(cases), 0

    seen: set[str] = set()
    unique: list[FocusCase] = []
    duplicate_count = 0
    for case in cases:
        if case.case_id in seen:
            duplicate_count += 1
            continue
        seen.add(case.case_id)
        unique.append(case)
    return tuple(unique), duplicate_count


def softmax(logits: Sequence[float]) -> tuple[float, ...]:
    largest = max(logits)
    exponents = [math.exp(value - largest) for value in logits]
    denominator = math.fsum(exponents)
    return tuple(value / denominator for value in exponents)


def build_class_stats(unique_cases: Sequence[FocusCase], class_count: int, config: FocusConfig) -> tuple[ClassStat, ...]:
    counts = [0 for _ in range(class_count)]
    for case in unique_cases:
        counts[case.label] += 1

    stats: list[ClassStat] = []
    for class_id, count in enumerate(counts):
        if count == 0:
            stats.append(ClassStat(class_id, 0, 0.0, None, True))
            continue
        if config.alpha_beta == 0.0:
            effective_number = 1.0
        else:
            effective_number = (1.0 - config.alpha_beta**count) / (1.0 - config.alpha_beta)
        stats.append(
            ClassStat(
                class_id=class_id,
                unique_cases=count,
                effective_number=effective_number,
                alpha=1.0 / effective_number,
                empty=False,
            )
        )
    return tuple(stats)


def build_plan(
    unique_cases: Sequence[FocusCase],
    class_count: int,
    config: FocusConfig,
) -> FocusPlan:
    stats = build_class_stats(unique_cases, class_count, config)
    total_base_weight = math.fsum(case.sample_weight for case in unique_cases)
    return FocusPlan(
        class_count=class_count,
        alphas=tuple(stat.alpha for stat in stats),
        total_base_weight=total_base_weight,
    )


def evaluate_case(case: FocusCase, plan: FocusPlan, config: FocusConfig) -> CaseContribution:
    loss, effective_weight, true_probability, gradient = evaluate_case_values(case, plan, config)
    alpha = plan.alphas[case.label]
    hard_weight = (1.0 - true_probability) ** config.focal_gamma
    assert alpha is not None

    return CaseContribution(
        case_id=case.case_id,
        node_id=case.node_id,
        label=case.label,
        true_probability=true_probability,
        hard_weight=hard_weight,
        class_alpha=alpha,
        effective_weight=effective_weight,
        loss=loss,
        gradient=tuple(gradient),
    )


def evaluate_case_values(
    case: FocusCase,
    plan: FocusPlan,
    config: FocusConfig,
) -> tuple[float, float, float, tuple[float, ...]]:
    """Return loss, effective weight, true probability, and gradient once."""

    case.validate(plan.class_count)
    probabilities = softmax(case.logits)
    true_probability = probabilities[case.label]
    alpha = plan.alphas[case.label]
    if alpha is None:
        raise RuntimeError(f"class {case.label} has no unique cases but contains case {case.case_id!r}")

    hard_weight = (1.0 - true_probability) ** config.focal_gamma
    effective_weight = case.sample_weight * alpha * hard_weight
    loss = effective_weight * (-math.log(true_probability))
    gradient: list[float] = []
    if hard_weight == 0.0:
        gradient = [0.0 for _ in probabilities]
    elif true_probability == 1.0:
        gradient = [0.0 for _ in probabilities]
    else:
        focal_factor = (
            config.focal_gamma
            * true_probability
            * math.log(true_probability)
            / (1.0 - true_probability)
            - 1.0
        )
        base_factor = case.sample_weight * alpha * hard_weight
        for class_id, probability in enumerate(probabilities):
            indicator = 1.0 if class_id == case.label else 0.0
            gradient.append(base_factor * (indicator - probability) * focal_factor)
    return loss, effective_weight, true_probability, tuple(gradient)


class FocalTrainingEngine:
    """Fused float64 engine with centralized planning and arbitrary chunks."""

    def __init__(self, config: FocusConfig | None = None) -> None:
        self.config = config or FocusConfig()
        self.config.validate()

    def plan_for(self, cases: Sequence[FocusCase], class_count: int) -> tuple[FocusPlan, tuple[ClassStat, ...], tuple[FocusCase, ...], int]:
        for case in cases:
            case.validate(class_count)
        unique, duplicates = deduplicate(cases, self.config)
        stats = build_class_stats(unique, class_count, self.config)
        return build_plan(unique, class_count, self.config), stats, unique, duplicates

    def evaluate(
        self,
        cases: Sequence[FocusCase],
        class_count: int,
        *,
        include_contributions: bool = True,
    ) -> FocusReport:
        plan, stats, unique, duplicates = self.plan_for(cases, class_count)
        accumulator = FocusAccumulator.create(plan, self.config, include_contributions)
        accumulator.add_many(unique)
        return accumulator.finish(len(unique), duplicates, stats)

    def evaluate_chunks(
        self,
        cases: Sequence[FocusCase],
        class_count: int,
        chunk_sizes: Sequence[int],
        *,
        include_contributions: bool = True,
    ) -> FocusReport:
        plan, stats, unique, duplicates = self.plan_for(cases, class_count)
        if sum(chunk_sizes) != len(unique) or any(size <= 0 for size in chunk_sizes):
            raise ValueError("chunk_sizes must be positive and sum to the unique case count")

        accumulator = FocusAccumulator.create(plan, self.config, include_contributions)
        start = 0
        for size in chunk_sizes:
            stop = start + size
            accumulator.add_many(unique[start:stop])
            start = stop
        return accumulator.finish(len(unique), duplicates, stats)


class CaseByCaseBaseline:
    """Deliberate per-case processing baseline used by the benchmark."""

    def __init__(self, config: FocusConfig | None = None) -> None:
        self.config = config or FocusConfig()
        self.config.validate()

    def evaluate(self, cases: Sequence[FocusCase], class_count: int) -> FocusReport:
        engine = FocalTrainingEngine(self.config)
        plan, stats, unique, duplicates = engine.plan_for(cases, class_count)
        return self.evaluate_with_plan(unique, plan, stats, duplicates)

    def evaluate_with_plan(
        self,
        unique: Sequence[FocusCase],
        plan: FocusPlan,
        stats: tuple[ClassStat, ...],
        duplicates: int,
    ) -> FocusReport:
        accumulator = FocusAccumulator.create(plan, self.config, True)
        for case in unique:
            # The baseline materializes a full per-case result before adding
            # it to aggregate bookkeeping.
            accumulator.add_case(case)
        return accumulator.finish(len(unique), duplicates, stats)
