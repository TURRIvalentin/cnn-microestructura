"""Tests for pinned backbone specs and model input conversion (skipped without torch/timm)."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("timm")

from dferrite.models.backbones import load_backbone_specs, to_model_input  # noqa: E402

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "models" / "backbones.yaml"


def test_specs_are_fully_pinned():
    specs = load_backbone_specs(CONFIG)
    assert set(specs) == {"resnet18", "efficientnet_b0", "convnext_tiny"}
    for spec in specs.values():
        assert len(spec.revision) == 40 and len(spec.sha256) == 64
        assert spec.size_bytes > 0
        assert spec.timm_name.endswith("in1k")


def test_to_model_input_replicates_grey_and_normalises():
    patches = np.stack([np.zeros((224, 224), np.uint8), np.full((224, 224), 255, np.uint8)])
    x = to_model_input(patches, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    assert tuple(x.shape) == (2, 3, 224, 224)
    assert float(x[0].min()) == pytest.approx(-1.0)
    assert float(x[1].max()) == pytest.approx(1.0)
    assert bool((x[:, 0] == x[:, 2]).all())
