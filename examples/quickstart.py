#!/usr/bin/env python3
"""Run a small end-to-end sharded distillation example."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for candidate in (
    ROOT,
    Path.home() / ".local" / "lib" / "python3.12" / "site-packages",
    Path("/home/hj/.local/lib/python3.12/site-packages"),
    Path("/usr/local/lib/python3.12/dist-packages"),
):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from distill_shard.scenarios import build_adversarial_scenario
from distill_shard.trainer import DistillationTrainer


def main() -> int:
    scenario = build_adversarial_scenario()
    registry = scenario.build_registry(include_pending=True)
    from distill_shard.scenarios import make_student_from_state

    trainer = DistillationTrainer(
        make_student_from_state(scenario),
        registry,
        temperature=10.0,
        backend="auto",
        parallel_workers=4,
    )
    result = trainer.run_batch(
        "quickstart-batch",
        scenario.student_order,
        scenario.x_in_student_order,
        temperature=10.0,
        apply_optimizer=True,
    )
    print(f"samples={len(result.sample_ids)} loss={result.loss:.12f}")
    print(f"backend={result.backend}")
    print(f"student_logits_shape={result.student_logits.shape}")
    print(f"gradient_shapes=" + ", ".join(
        f"{name}:{tuple(getattr(result.gradients, name).shape)}"
        for name in ("w1", "b1", "w2", "b2")
    ))
    print("registry=", registry.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
