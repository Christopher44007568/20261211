"""Deterministic adversarial fixtures and centralized high-precision oracles."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .model import TwoLayerStudent
from .shards import CONFIRMED, PENDING, TeacherRegistry, TeacherShard, canonical_sample_order


DEFAULT_NUM_CLASSES = 8
DEFAULT_INPUT_DIM = 12
DEFAULT_HIDDEN_DIM = 24
DEFAULT_SAMPLE_COUNT = 32
EXTREME_TEMPERATURES = (1e-6, 0.5, 10.0, 1e6)


@dataclass
class AdversarialScenario:
    num_classes: int
    input_dim: int
    hidden_dim: int
    sample_ids: list[str]
    student_order: list[str]
    x_by_id: dict[str, np.ndarray]
    initial_state: dict[str, np.ndarray]
    shards: list[TeacherShard]
    temperatures: tuple[float, ...]
    late_shard_id: str

    @property
    def x_in_student_order(self) -> np.ndarray:
        return np.ascontiguousarray(np.stack([self.x_by_id[sid] for sid in self.student_order]))

    def confirmed_shards(self) -> list[TeacherShard]:
        return [replace(shard, status=CONFIRMED) for shard in self.shards]

    def build_registry(self, *, include_pending: bool = False) -> TeacherRegistry:
        registry = TeacherRegistry(self.num_classes)
        for shard in self.shards:
            if shard.status == PENDING and not include_pending:
                registry.offer(shard)
            else:
                registry.offer(replace(shard, status=CONFIRMED))
        return registry


def build_adversarial_scenario(
    *,
    seed: int = 50018,
    num_classes: int = DEFAULT_NUM_CLASSES,
    input_dim: int = DEFAULT_INPUT_DIM,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    sample_count: int = DEFAULT_SAMPLE_COUNT,
) -> AdversarialScenario:
    if sample_count != 32:
        raise ValueError("the built-in adversarial fixture uses 32 samples and four 8-row shards")
    rng = np.random.default_rng(seed)
    sample_ids = [f"sample_{index:03d}" for index in range(sample_count)]

    student_seed = seed + 1
    initial_student = TwoLayerStudent(
        input_dim, hidden_dim, num_classes, seed=student_seed
    )
    initial_state = initial_student.state_dict()

    features = rng.normal(size=(sample_count, input_dim)).astype(np.float64)
    x_by_id = {
        sample_id: features[index].copy()
        for index, sample_id in enumerate(sample_ids)
    }
    student_permutation = rng.permutation(sample_count).tolist()
    student_order = [sample_ids[index] for index in student_permutation]

    class_subsets = [
        list(range(num_classes)),
        [0, 2, 4, 6],
        [1, 3, 5, 7],
        [0, 1, 3, 4, 6, 7],
    ]
    shard_names = ["shard-full", "shard-even-classes", "shard-odd-classes", "shard-late"]
    shards: list[TeacherShard] = []

    empty_logits = np.empty((0, 2), dtype=np.float64)
    shards.append(
        TeacherShard(
            shard_id="shard-empty",
            sample_ids=[],
            logits=empty_logits,
            class_ids=[0, 1],
            status=CONFIRMED,
            sequence=0,
            source="synthetic-empty-teacher-shard",
        )
    )

    for shard_index, start in enumerate(range(0, sample_count, 8)):
        canonical_indices = list(range(start, min(start + 8, sample_count)))
        shard_sample_ids = [sample_ids[index] for index in canonical_indices]
        class_ids = class_subsets[shard_index]
        raw_logits = rng.normal(loc=0.0, scale=2.2, size=(len(canonical_indices), len(class_ids)))
        # Deterministic class offsets make omitted columns materially different.
        for local_class, global_class in enumerate(class_ids):
            raw_logits[:, local_class] += 0.35 * (global_class - num_classes / 2.0)
        row_permutation = rng.permutation(len(canonical_indices)).tolist()
        aligned_ids = [shard_sample_ids[index] for index in row_permutation]
        aligned_logits = np.ascontiguousarray(raw_logits[row_permutation])
        status = PENDING if shard_names[shard_index] == "shard-late" else CONFIRMED
        shards.append(
            TeacherShard(
                shard_id=shard_names[shard_index],
                sample_ids=aligned_ids,
                logits=aligned_logits,
                class_ids=class_ids,
                status=status,
                sequence=shard_index + 1,
                source=f"synthetic-{shard_names[shard_index]}",
            )
        )

    return AdversarialScenario(
        num_classes=num_classes,
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        sample_ids=canonical_sample_order(sample_ids),
        student_order=student_order,
        x_by_id=x_by_id,
        initial_state=initial_state,
        shards=shards,
        temperatures=EXTREME_TEMPERATURES,
        late_shard_id="shard-late",
    )


def make_student_from_state(scenario: AdversarialScenario) -> TwoLayerStudent:
    return TwoLayerStudent(
        scenario.input_dim,
        scenario.hidden_dim,
        scenario.num_classes,
        seed=50019,
        w1=scenario.initial_state["w1"].copy(),
        b1=scenario.initial_state["b1"].copy(),
        w2=scenario.initial_state["w2"].copy(),
        b2=scenario.initial_state["b2"].copy(),
    )


def centralized_numpy_reference(
    scenario: AdversarialScenario,
    temperature: float,
    *,
    sample_order: list[str] | None = None,
    x_rows: np.ndarray | None = None,
    registry: TeacherRegistry | None = None,
) -> dict[str, Any]:
    """Float64 centralized reference with all confirmed teacher outputs merged."""

    order = list(sample_order or scenario.student_order)
    x = scenario.x_in_student_order if x_rows is None else np.asarray(x_rows, dtype=np.float64)
    if registry is None:
        registry = scenario.build_registry()
    teacher_matrix, _ = registry.build_dense_teacher(order)
    student = make_student_from_state(scenario)
    logits = student.forward(x)
    from .numeric import kd_loss_and_logit_gradient

    kd = kd_loss_and_logit_gradient(logits, teacher_matrix, temperature)
    gradients = student.backward(kd.d_student_logits)
    return {
        "loss": kd.loss,
        "student_logits": logits,
        "teacher_matrix": teacher_matrix,
        "gradients": gradients.as_dict(),
        "student_probs": kd.student_probs,
        "teacher_probs": kd.teacher_probs,
        "backend": "centralized-numpy-float64",
    }


def centralized_torch_reference(
    scenario: AdversarialScenario,
    temperature: float,
    *,
    sample_order: list[str] | None = None,
    x_rows: np.ndarray | None = None,
    registry: TeacherRegistry | None = None,
) -> dict[str, Any] | None:
    """Independent PyTorch float64 autograd oracle when PyTorch is installed."""

    try:
        import torch
    except Exception:
        return None

    order = list(sample_order or scenario.student_order)
    x_numpy = scenario.x_in_student_order if x_rows is None else np.asarray(x_rows, dtype=np.float64)
    if registry is None:
        registry = scenario.build_registry()
    teacher_numpy, _ = registry.build_dense_teacher(order)
    state = scenario.initial_state

    x = torch.tensor(x_numpy, dtype=torch.float64)
    teacher = torch.tensor(teacher_numpy, dtype=torch.float64)
    w1 = torch.tensor(state["w1"], dtype=torch.float64, requires_grad=True)
    b1 = torch.tensor(state["b1"], dtype=torch.float64, requires_grad=True)
    w2 = torch.tensor(state["w2"], dtype=torch.float64, requires_grad=True)
    b2 = torch.tensor(state["b2"], dtype=torch.float64, requires_grad=True)

    z1 = x @ w1 + b1
    activation = torch.relu(z1)
    logits = activation @ w2 + b2
    student_probs = torch.softmax(logits / temperature, dim=1)
    teacher_probs = torch.softmax(teacher / temperature, dim=1)
    log_student = torch.log_softmax(logits / temperature, dim=1)
    log_teacher = torch.log_softmax(teacher / temperature, dim=1)
    positive_teacher = teacher_probs > 0.0
    safe_log_teacher = torch.where(
        positive_teacher, log_teacher, torch.zeros_like(log_teacher)
    )
    kl_terms = teacher_probs * (safe_log_teacher - log_student)
    loss = temperature * temperature * torch.sum(kl_terms, dim=1).mean()
    loss.backward()

    return {
        "loss": float(loss.detach().numpy()),
        "student_logits": logits.detach().numpy().copy(),
        "gradients": {
            "w1": w1.grad.numpy().copy(),
            "b1": b1.grad.numpy().copy(),
            "w2": w2.grad.numpy().copy(),
            "b2": b2.grad.numpy().copy(),
        },
        "backend": f"pytorch-{torch.__version__}-float64",
    }
