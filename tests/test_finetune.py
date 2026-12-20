"""Tests for the pre-registered fine-tuning loop (E7)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from dferrite.train.finetune import (  # noqa: E402
    CHECKPOINT,
    FinetuneConfig,
    augment,
    class_weights,
    lr_factor,
    parameter_groups,
    predict_logits,
    seed_everything,
    train_fold,
)

PREREG = Path("configs/experiments/phase2_preregistration.yaml")
MEAN, STD = (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)


class TinyNet(torch.nn.Module):
    """Minimal timm-like model: conv + BatchNorm + pooled linear head."""

    def __init__(self, n_classes: int = 3) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3)
        self.bn = torch.nn.BatchNorm2d(4)
        self.fc = torch.nn.Linear(4, n_classes)

    def get_classifier(self) -> torch.nn.Module:
        return self.fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.relu(self.bn(self.conv(x))).mean(dim=(2, 3)))


def _data(n: int = 9) -> tuple[list[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(0)
    images = [rng.integers(0, 256, size=(40, 48), dtype=np.uint8) for _ in range(n)]
    return images, np.arange(n) % 3


def _cfg(epochs: int = 2) -> FinetuneConfig:
    return FinetuneConfig(epochs=epochs, crops_per_image=2, crop_size=32, batch_size=4)


def test_config_matches_preregistration():
    e7 = next(
        e
        for e in yaml.safe_load(PREREG.read_text(encoding="utf-8"))["experiments"]
        if e["id"] == "E7"
    )
    assert FinetuneConfig.from_preregistration(e7) == FinetuneConfig()


def test_lr_schedule_warmup_then_cosine_to_zero():
    f = lr_factor(steps_per_epoch=10, epochs=6, warmup_start=0.01)
    assert f(0) == pytest.approx(0.01)
    assert all(f(s) < f(s + 1) for s in range(9))
    assert f(10) == pytest.approx(1.0)
    assert all(f(s) >= f(s + 1) for s in range(10, 59))
    assert f(60) == pytest.approx(0.0, abs=1e-12)


def test_class_weights_inverse_frequency():
    w = class_weights(np.array([0, 0, 0, 1]), 2)
    assert w.tolist() == pytest.approx([4 / 6, 2.0])
    with pytest.raises(ValueError, match="every class"):
        class_weights(np.array([0, 0]), 2)


def test_parameter_groups_split_head_and_decay():
    groups = {g["name"]: g for g in parameter_groups(TinyNet(), FinetuneConfig())}
    assert groups["head_decay"]["lr"] == 1e-3 and groups["head_decay"]["weight_decay"] == 0.05
    assert groups["head_no_decay"]["weight_decay"] == 0.0
    assert groups["backbone_decay"]["lr"] == 1e-4
    # conv bias, BN weight and BN bias are not decayed
    assert len(groups["backbone_no_decay"]["params"]) == 3


def test_augment_keeps_shape_and_range():
    torch.manual_seed(0)
    patch = torch.rand(1, 32, 32)
    for _ in range(20):
        out = augment(patch, FinetuneConfig())
        assert out.shape == patch.shape
        assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def _train(tmp: Path, cfg: FinetuneConfig, log=lambda _: None) -> torch.nn.Module:  # noqa: ANN001
    seed_everything(7)
    model = TinyNet()
    images, labels = _data()
    return train_fold(model, images, labels, 3, cfg, 7, tmp, MEAN, STD, log=log).model


def test_resume_reproduces_uninterrupted_run(tmp_path: Path):
    reference = _train(tmp_path / "a", _cfg())

    def crash_after_first_epoch(message: str) -> None:
        if message.startswith("epoch 1/"):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _train(tmp_path / "b", _cfg(), log=crash_after_first_epoch)
    assert torch.load(tmp_path / "b" / CHECKPOINT, weights_only=False)["epoch"] == 1
    resumed = _train(tmp_path / "b", _cfg())
    for (name, a), b in zip(
        reference.state_dict().items(), resumed.state_dict().values(), strict=True
    ):
        assert torch.equal(a, b), name


def test_finished_fold_is_not_retrained(tmp_path: Path):
    _train(tmp_path, _cfg())
    messages: list[str] = []
    _train(tmp_path, _cfg(), log=messages.append)
    assert messages == ["resumed after epoch 2"]


def test_predict_logits_uses_eval_mode():
    model = TinyNet().train()
    patches = np.random.default_rng(0).integers(0, 256, size=(5, 32, 32), dtype=np.uint8)
    logits = predict_logits(model, patches, MEAN, STD, batch_size=2)
    assert logits.shape == (5, 3)
    assert not model.training
    np.testing.assert_allclose(logits[:2], predict_logits(model, patches[:2], MEAN, STD))
