"""JSONL serialization for teacher shards and small deterministic fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .scenarios import AdversarialScenario
from .shards import TeacherShard


def write_shards_jsonl(path: str | Path, shards: Iterable[TeacherShard]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for shard in shards:
            handle.write(json.dumps(shard.to_state(), ensure_ascii=False, sort_keys=True))
            handle.write("\n")
    return output


def read_shards_jsonl(path: str | Path) -> list[TeacherShard]:
    shards: list[TeacherShard] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                state = json.loads(line)
                shards.append(TeacherShard.from_state(state))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid teacher shard JSONL at {path}:{line_number}: {exc}") from exc
    return shards


def write_adversarial_fixture(directory: str | Path, scenario: AdversarialScenario) -> dict[str, Path]:
    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    student_path = output_dir / "student.npz"
    np.savez(
        student_path,
        sample_ids=np.asarray(scenario.student_order, dtype=object),
        x=scenario.x_in_student_order,
        w1=scenario.initial_state["w1"],
        b1=scenario.initial_state["b1"],
        w2=scenario.initial_state["w2"],
        b2=scenario.initial_state["b2"],
        temperatures=np.asarray(scenario.temperatures, dtype=np.float64),
    )
    shards_path = output_dir / "teacher_shards.jsonl"
    write_shards_jsonl(shards_path, scenario.shards)
    manifest = {
        "uid": "5-0018",
        "num_classes": scenario.num_classes,
        "input_dim": scenario.input_dim,
        "hidden_dim": scenario.hidden_dim,
        "sample_count": len(scenario.sample_ids),
        "student_order": scenario.student_order,
        "late_shard_id": scenario.late_shard_id,
        "temperatures": list(scenario.temperatures),
        "files": {"student": student_path.name, "teacher_shards": shards_path.name},
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"student": student_path, "shards": shards_path, "manifest": manifest_path}
