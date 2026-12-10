"""Sample-to-perturbation binding verification and audit records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .identity import tensor_digest
from .plan import ShardPlan


class BindingError(RuntimeError):
    """Raised when a sample, shard owner, or perturbation identity is inconsistent."""


@dataclass
class StepBindingAudit:
    step: int
    expected_samples: int
    observed_samples: int
    worker_count: int
    plan_id: str
    owner_violations: list[dict[str, Any]] = field(default_factory=list)
    duplicate_ids: list[int] = field(default_factory=list)
    missing_ids: list[int] = field(default_factory=list)
    extra_ids: list[int] = field(default_factory=list)
    digest_mismatches: list[dict[str, Any]] = field(default_factory=list)
    alignment_errors: list[dict[str, Any]] = field(default_factory=list)
    amplitude_violations: list[dict[str, Any]] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (
            self.owner_violations
            or self.duplicate_ids
            or self.missing_ids
            or self.extra_ids
            or self.digest_mismatches
            or self.alignment_errors
            or self.amplitude_violations
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "plan_id": self.plan_id,
            "worker_count": self.worker_count,
            "expected_samples": self.expected_samples,
            "observed_samples": self.observed_samples,
            "ok": self.ok,
            "owner_violations": self.owner_violations,
            "duplicate_ids": self.duplicate_ids,
            "missing_ids": self.missing_ids,
            "extra_ids": self.extra_ids,
            "digest_mismatches": self.digest_mismatches,
            "alignment_errors": self.alignment_errors,
            "amplitude_violations": self.amplitude_violations,
            "records": self.records,
        }


def verify_step_binding(
    *,
    plan: ShardPlan,
    results: list[Any],
    expected_delta_by_id=None,
    epsilon: float,
    amplitude_tolerance: float = 1.0e-12,
    digest_check: bool = True,
) -> StepBindingAudit:
    """Verify every returned row is bound to the sample and delta in its plan.

    ``expected_delta_by_id`` is a canonical tensor whose row index is the global
    sample id.  It is the perturbation package sent to the workers for this
    step.  The check is deliberately identity-based rather than order-based.
    """
    audit = StepBindingAudit(
        step=plan.step,
        expected_samples=plan.permutation.shape[0],
        observed_samples=sum(int(result.sample_ids.shape[0]) for result in results),
        worker_count=plan.worker_count,
        plan_id=plan.plan_id,
    )
    owner_by_sample = plan.owner_map()

    seen: set[int] = set()
    observed_order: list[int] = []

    for result in results:
        rank = int(result.rank)
        if rank < 0 or rank >= plan.worker_count:
            audit.owner_violations.append(
                {"rank": rank, "reason": "rank outside plan"}
            )
            continue

        shard = plan.shard_for_rank(rank)
        reported_ids = np.asarray(result.sample_ids, dtype=np.int64).reshape(-1)
        expected_ids = shard.sample_ids.astype(np.int64, copy=False)

        if reported_ids.shape != expected_ids.shape or not np.array_equal(
            reported_ids, expected_ids
        ):
            audit.alignment_errors.append(
                {
                    "rank": rank,
                    "reason": "returned rows are not in the planned shard order",
                    "expected_ids": [int(x) for x in expected_ids],
                    "observed_ids": [int(x) for x in reported_ids],
                }
            )

        if int(getattr(result, "worker_pid", -1)) <= 0:
            audit.alignment_errors.append({"rank": rank, "reason": "missing worker pid"})

        applied_delta = getattr(result, "used_delta", None)
        if applied_delta is not None:
            applied_delta = applied_delta.detach().cpu()
            if applied_delta.shape[0] != reported_ids.shape[0]:
                audit.alignment_errors.append(
                    {
                        "rank": rank,
                        "reason": "delta row count does not match sample ids",
                    }
                )

        for local_index, sample_id in enumerate(reported_ids):
            sid = int(sample_id)
            observed_order.append(sid)
            if sid in seen:
                audit.duplicate_ids.append(sid)
            seen.add(sid)

            owner = int(owner_by_sample[sid]) if 0 <= sid < plan.permutation.shape[0] else -1
            if owner != rank:
                audit.owner_violations.append(
                    {"sample_id": sid, "reported_rank": rank, "planned_rank": owner}
                )

            record = {
                "sample_id": sid,
                "step": plan.step,
                "worker_rank": rank,
                "plan_id": plan.plan_id,
                "epsilon": float(epsilon),
            }
            if applied_delta is not None and local_index < applied_delta.shape[0]:
                row = applied_delta[local_index]
                max_abs = float(row.abs().max().item()) if row.numel() else 0.0
                l2 = float(row.reshape(-1).norm().item()) if row.numel() else 0.0
                digest = tensor_digest(row) if digest_check else ""
                record.update(
                    {
                        "max_abs_delta": max_abs,
                        "l2_delta": l2,
                        "delta_digest": digest,
                        "delta_shape": list(row.shape),
                    }
                )

                if max_abs > 0.0 and abs(max_abs - float(epsilon)) > amplitude_tolerance:
                    audit.amplitude_violations.append(
                        {
                            "sample_id": sid,
                            "rank": rank,
                            "max_abs_delta": max_abs,
                            "expected_epsilon": float(epsilon),
                        }
                    )

                if expected_delta_by_id is not None and sid < expected_delta_by_id.shape[0]:
                    expected_row = expected_delta_by_id[sid].detach().cpu()
                    if expected_row.shape != row.shape:
                        audit.digest_mismatches.append(
                            {
                                "sample_id": sid,
                                "reason": "shape mismatch",
                                "expected_shape": list(expected_row.shape),
                                "actual_shape": list(row.shape),
                            }
                        )
                    else:
                        difference = float((row - expected_row).abs().max().item())
                        if difference > 1.0e-12:
                            audit.digest_mismatches.append(
                                {
                                    "sample_id": sid,
                                    "rank": rank,
                                    "max_abs_difference_from_sent_delta": difference,
                                    "expected_digest": tensor_digest(expected_row),
                                    "actual_digest": digest,
                                }
                            )
            audit.records.append(record)

    expected_ids = set(range(plan.permutation.shape[0]))
    observed_set = set(observed_order)
    audit.missing_ids = sorted(expected_ids - observed_set)
    audit.extra_ids = sorted(observed_set - expected_ids)

    if not audit.ok:
        raise BindingError(
            f"step {plan.step} binding verification failed: "
            f"owners={len(audit.owner_violations)}, duplicates={len(audit.duplicate_ids)}, "
            f"missing={len(audit.missing_ids)}, digest={len(audit.digest_mismatches)}, "
            f"alignment={len(audit.alignment_errors)}, amplitude={len(audit.amplitude_violations)}"
        )
    return audit
