"""Tests for class activation maps."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from dferrite.interpret.cam import (  # noqa: E402
    class_maps,
    discriminative_maps,
    gradcam,
    head_from_linear,
    head_from_probe,
    stitch,
    upsample,
)

CLASSES = ["c", "a", "b"]  # deliberately not sorted


@pytest.fixture(scope="module")
def probe_and_maps():
    rng = np.random.default_rng(0)
    y = np.array(["a", "b", "c"])[rng.integers(0, 3, 60)]
    maps = rng.gamma(2.0, size=(60, 8, 7, 7))
    maps[y == "a", 0] += 2.0  # some class signal
    pooled = maps.mean(axis=(2, 3))
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    probe.fit(pooled, y)
    return probe, maps, pooled


def test_cam_spatial_mean_equals_the_probe_logit(probe_and_maps):
    probe, maps, pooled = probe_and_maps
    head = head_from_probe(probe, CLASSES)
    cams = class_maps(maps, head)
    order = [list(probe.classes_).index(c) for c in CLASSES]
    expected = probe.decision_function(pooled)[:, order]
    np.testing.assert_allclose(cams.mean(axis=(2, 3)), expected, atol=1e-10)
    np.testing.assert_allclose(head.logits(pooled), expected, atol=1e-10)


def test_discriminative_maps_keep_softmax(probe_and_maps):
    probe, maps, pooled = probe_and_maps
    head = head_from_probe(probe, CLASSES)
    d = discriminative_maps(class_maps(maps, head)).mean(axis=(2, 3))
    proba = np.exp(d) / np.exp(d).sum(axis=1, keepdims=True)
    order = [list(probe.classes_).index(c) for c in CLASSES]
    np.testing.assert_allclose(proba, probe.predict_proba(pooled)[:, order], atol=1e-10)


def test_head_from_linear_matches_layer():
    layer = torch.nn.Linear(4, 3)
    head = head_from_linear(layer, CLASSES)
    x = torch.randn(5, 4)
    np.testing.assert_allclose(
        head.logits(x.double().numpy()), layer(x).detach().numpy(), atol=1e-6
    )


def test_stitch_averages_overlaps():
    maps = np.stack([np.zeros((2, 2)), np.ones((2, 2))])
    out = stitch(maps, [(0, 0), (2, 0)], patch_size=4, box=(0, 0, 6, 4))
    assert out.shape == (4, 6)
    np.testing.assert_allclose(out[:, :2], 0.0)
    np.testing.assert_allclose(out[:, 2:4], 0.5)
    np.testing.assert_allclose(out[:, 4:], 1.0)


def test_stitch_marks_uncovered_pixels_nan():
    out = stitch(np.ones((1, 2, 2)), [(0, 0)], patch_size=2, box=(0, 0, 3, 2))
    assert np.isnan(out[:, 2]).all() and (out[:, :2] == 1).all()


def test_upsample_keeps_constants():
    np.testing.assert_allclose(upsample(np.full((2, 7, 7), 3.0), 224), 3.0)


def test_gradcam_shape_and_sign():
    timm = pytest.importorskip("timm")
    torch.manual_seed(0)
    model = timm.create_model("resnet18", pretrained=False, num_classes=0).eval()
    head = head_from_linear(torch.nn.Linear(512, 3), CLASSES)
    x = torch.randn(2, 3, 64, 64)
    maps = gradcam(model, model.layer3, head, x, [0, 2])
    assert maps.shape == (2, 4, 4)
    assert (maps >= 0).all()
    assert all(p.grad is None for p in model.parameters())


def test_render_explanation_writes_image(tmp_path):
    pytest.importorskip("matplotlib")
    from PIL import Image

    from dferrite.interpret.figures import ExplanationRow, render_explanation

    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(120, 160), dtype=np.uint8)
    row = ExplanationRow(
        "probe", image, rng.normal(size=image.shape), rng.random(image.shape), "a", "p = 0.9"
    )
    out = tmp_path / "fig.jpg"
    render_explanation([row, row], "title", "caption: attribution", out, scale=0.5)
    with Image.open(out) as im:
        assert im.format == "JPEG" and im.size[0] > 100


def test_overlays_alpha_follow_magnitude():
    from dferrite.interpret.figures import magnitude_overlay, signed_overlay

    s = signed_overlay(np.array([[-2.0, 0.0, 1.0]]), vmax=1.0)
    assert (
        s[0, 0, 3] == pytest.approx(0.75) and s[0, 1, 3] == 0 and s[0, 2, 3] == pytest.approx(0.75)
    )
    assert s[0, 0, 2] > s[0, 0, 0]  # negative is blue
    m = magnitude_overlay(np.array([[0.0, 0.5]]), vmax=1.0)
    assert m[0, 0, 3] == 0 and m[0, 1, 3] == pytest.approx(0.375)
