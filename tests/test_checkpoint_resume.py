import copy

import pytest
import torch
from torch.nn import functional as F

import qat_perchannel as qat


def train_steps(model, x, y, steps, optimizer):
    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().item()))
    return losses


def make_template():
    torch.manual_seed(20261211)
    return qat.QATMLP(
        in_features=8,
        hidden_features=16,
        out_features=4,
        backend="reference",
        channel_block=3,
    )


def test_checkpoint_resume_matches_uninterrupted_trajectory(tmp_path):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(31)
        x = torch.randn(24, 8)
        y = torch.randn(24, 4)

        template = make_template()
        uninterrupted = copy.deepcopy(template)
        optimizer_full = torch.optim.SGD(
            uninterrupted.parameters(), lr=0.02, momentum=0.9
        )
        full_losses = train_steps(uninterrupted, x, y, 5, optimizer_full)

        resuming = copy.deepcopy(template)
        optimizer_resume = torch.optim.SGD(
            resuming.parameters(), lr=0.02, momentum=0.9
        )
        first_losses = train_steps(resuming, x, y, 3, optimizer_resume)
        assert first_losses == full_losses[:3]

        checkpoint_path = tmp_path / "qat-checkpoint.pt"
        manifest = qat.save_checkpoint(
            checkpoint_path,
            resuming,
            optimizer_resume,
            step=3,
            cursor=3,
            config={"model": "QATMLP", "lr": 0.02, "momentum": 0.9, "steps": 5},
        )
        assert "fc1.quantizer.scale" in manifest
        assert (tmp_path / "qat-checkpoint.json").is_file()

        restored = copy.deepcopy(template)
        optimizer_restored = torch.optim.SGD(
            restored.parameters(), lr=0.02, momentum=0.9
        )
        state = qat.load_checkpoint(
            checkpoint_path, restored, optimizer_restored
        )
        assert state.step == 3
        assert state.cursor == 3
        assert state.audit.ok

        resumed_losses = train_steps(restored, x, y, 2, optimizer_restored)
        assert resumed_losses == pytest.approx(full_losses[3:], abs=1e-12)

        for name, expected in uninterrupted.state_dict().items():
            actual = restored.state_dict()[name]
            assert actual.shape == expected.shape, name
            assert torch.equal(actual, expected), name
    finally:
        torch.set_num_threads(previous_threads)


def test_scale_drift_is_detected_and_metrics_are_void(tmp_path):
    torch.manual_seed(32)
    model = qat.QATMLP(8, 12, 4, backend="reference")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    x = torch.randn(8, 8)
    y = torch.randn(8, 4)
    train_steps(model, x, y, 2, optimizer)

    checkpoint_path = tmp_path / "qat.pt"
    qat.save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        step=2,
        config={"model": "QATMLP"},
        cursor=2,
    )

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    drifted_name = "fc1.quantizer.scale"
    payload["model_state_dict"][drifted_name].add_(torch.tensor(0.001))
    tampered_path = tmp_path / "qat-drifted.pt"
    torch.save(payload, tampered_path)

    audit = qat.audit_checkpoint(tampered_path)
    assert not audit.ok
    assert drifted_name in audit.mismatches
    void_report = qat.scale_drift_void_report(audit)
    assert void_report["scale_drift_detected"] is True
    assert void_report["metrics_valid"] is False
    assert void_report["all_metrics_void"] is True

    fresh_model = qat.QATMLP(8, 12, 4, backend="reference")
    fresh_optimizer = torch.optim.SGD(fresh_model.parameters(), lr=0.01)
    with pytest.raises(qat.ScaleDriftError):
        qat.load_checkpoint(tampered_path, fresh_model, fresh_optimizer)


def test_missing_checkpoint_audit_returns_invalid_not_raises(tmp_path):
    audit = qat.audit_checkpoint(tmp_path / "missing.pt")
    assert audit.ok is False
    assert audit.error is not None
