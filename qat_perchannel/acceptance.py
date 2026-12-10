"""End-to-end contract checks used by ``run_all_tests.py`` and ``acceptance.py``."""

from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Any, Dict

import torch
from torch.nn import functional as F

from .checkpoint import (
    audit_checkpoint,
    load_checkpoint,
    save_checkpoint,
    scale_drift_void_report,
)
from .distributed import (
    partition_from_assignment,
    partition_sample_indices,
    run_partition_equivalence,
)
from .modules import QATMLP, QuantizedLinear


def _train(model, x, y, steps, optimizer):
    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().item()))
    return losses


def run_partition_contract() -> Dict[str, Any]:
    torch.manual_seed(20261211)
    n, in_features, out_features = 41, 8, 4
    x64 = torch.randn(n, in_features, dtype=torch.float64)
    y64 = torch.randn(n, out_features, dtype=torch.float64)
    template64 = QuantizedLinear(
        in_features, out_features, backend="blocked", channel_block=5
    ).double()
    partitions64 = [
        partition_sample_indices(n, units=1),
        partition_sample_indices(n, units=4),
        partition_sample_indices(n, sizes=[0, 2, 3, 7, 11, 18]),
        partition_sample_indices(n, units=6, strategy="round_robin"),
        partition_from_assignment([i % 5 for i in range(n)], units=5),
        partition_sample_indices(n, units=9, strategy="random_contiguous", seed=8),
    ]
    batch_report = run_partition_equivalence(
        template64,
        x64,
        y64,
        partitions64,
        accumulation_dtype=torch.float64,
        gradient_mode="batch",
    )

    torch.manual_seed(20261212)
    x32 = torch.randn(23, 6) * 0.2
    y32 = torch.randn(23, 3) * 0.2
    template32 = QuantizedLinear(6, 3, backend="blocked", channel_block=3)
    partitions32 = [
        partition_sample_indices(23, units=1),
        partition_sample_indices(23, units=3),
        partition_sample_indices(23, sizes=[0, 4, 9, 10]),
        partition_sample_indices(23, units=5, strategy="round_robin"),
    ]
    canonical_report = run_partition_equivalence(
        template32,
        x32,
        y32,
        partitions32,
        accumulation_dtype=torch.float32,
        gradient_mode="sample_canonical",
    )

    passed = (
        batch_report["passed"]
        and canonical_report["passed"]
        and batch_report["global_max_gradient_abs_diff"] < 1e-6
        and canonical_report["global_max_gradient_abs_diff"] < 1e-6
    )
    return {
        "passed": passed,
        "float64_batch": {
            "global_max_gradient_abs_diff": batch_report["global_max_gradient_abs_diff"],
            "global_max_quantization_diff": batch_report["global_max_quantization_diff"],
            "topology_count": batch_report["topology_count"],
        },
        "float32_canonical_samples": {
            "global_max_gradient_abs_diff": canonical_report["global_max_gradient_abs_diff"],
            "global_max_quantization_diff": canonical_report["global_max_quantization_diff"],
            "topology_count": canonical_report["topology_count"],
        },
        "threshold": 1e-6,
    }


def run_resume_contract() -> Dict[str, Any]:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(20261213)
        x = torch.randn(32, 10)
        y = torch.randn(32, 6)
        template = QATMLP(
            in_features=10,
            hidden_features=20,
            out_features=6,
            backend="reference",
            channel_block=4,
        )

        uninterrupted = copy.deepcopy(template)
        optimizer_full = torch.optim.SGD(uninterrupted.parameters(), lr=0.015, momentum=0.9)
        full_losses = _train(uninterrupted, x, y, 6, optimizer_full)

        resuming = copy.deepcopy(template)
        optimizer_resume = torch.optim.SGD(resuming.parameters(), lr=0.015, momentum=0.9)
        first_losses = _train(resuming, x, y, 4, optimizer_resume)

        with tempfile.TemporaryDirectory(prefix="qat-resume-") as directory:
            checkpoint = Path(directory) / "qat-checkpoint.pt"
            save_checkpoint(
                checkpoint,
                resuming,
                optimizer_resume,
                step=4,
                cursor=4,
                config={"model": "QATMLP", "lr": 0.015, "momentum": 0.9, "steps": 6},
            )

            restored = copy.deepcopy(template)
            optimizer_restored = torch.optim.SGD(
                restored.parameters(), lr=0.015, momentum=0.9
            )
            loaded = load_checkpoint(checkpoint, restored, optimizer_restored)
            assert loaded.audit.ok
            resumed_losses = _train(restored, x, y, 2, optimizer_restored)

            state_diffs = []
            for name, expected in uninterrupted.state_dict().items():
                actual = restored.state_dict()[name]
                state_diffs.append(float((actual - expected).abs().max().item()))
            max_state_diff = max(state_diffs)
            loss_diff = max(
                abs(a - b) for a, b in zip(resumed_losses, full_losses[4:])
            )

            # Deliberately drift one scale after saving and verify the audit
            # voids the run rather than silently accepting a changed scale.
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            payload["model_state_dict"]["fc1.quantizer.scale"].add_(
                torch.tensor(1e-4)
            )
            drifted = Path(directory) / "qat-drifted.pt"
            torch.save(payload, drifted)
            drift_audit = audit_checkpoint(drifted)
            drift_report = scale_drift_void_report(drift_audit)

        resume_exact = max_state_diff == 0.0 and loss_diff < 1e-12 and first_losses == full_losses[:4]
        drift_detected = (
            not drift_audit.ok
            and drift_report["scale_drift_detected"]
            and drift_report["all_metrics_void"]
        )
        return {
            "passed": resume_exact and drift_detected,
            "resume_max_parameter_abs_diff": max_state_diff,
            "resume_max_loss_abs_diff": loss_diff,
            "checkpoint_step": loaded.step,
            "scale_drift_detected": drift_detected,
            "drift_metrics_void": drift_report["all_metrics_void"],
        }
    finally:
        torch.set_num_threads(previous_threads)


def run_contract_checks(output_path: Path | str | None = None) -> Dict[str, Any]:
    partition = run_partition_contract()
    resume = run_resume_contract()
    report = {
        "schema": "qat-perchannel-contract/1",
        "passed": bool(partition["passed"] and resume["passed"]),
        "partition": partition,
        "checkpoint_resume": resume,
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = run_contract_checks(Path("artifacts/contract-report.json"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
