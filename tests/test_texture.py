"""Tests for GLCM + LBP texture features."""

import numpy as np
import pytest

pytest.importorskip("skimage")

from dferrite.models.texture import feature_names, texture_features  # noqa: E402


@pytest.fixture
def patch() -> np.ndarray:
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (224, 224)).astype(np.float64)
    # Smooth a little so the texture is not pure noise.
    smooth = (base + np.roll(base, 1, 0) + np.roll(base, 1, 1) + np.roll(base, -1, 0)) / 4
    return smooth.astype(np.uint8)


def test_length_matches_names(patch: np.ndarray):
    assert texture_features(patch).shape == (len(feature_names()),) == (48,)


def test_constant_patch_has_no_nan():
    assert np.isfinite(texture_features(np.full((224, 224), 128, np.uint8))).all()


def test_lbp_histograms_are_normalised(patch: np.ndarray):
    feats = texture_features(patch)
    assert feats[20:30].sum() == pytest.approx(1.0)
    assert feats[30:].sum() == pytest.approx(1.0)


def test_features_are_rotation_invariant(patch: np.ndarray):
    """GLCM is averaged over 4 angles and LBP is rotation-invariant uniform."""
    original = texture_features(patch)
    rotated = texture_features(np.rot90(patch).copy())
    np.testing.assert_allclose(rotated, original, rtol=1e-6, atol=1e-9)


def test_features_ignore_global_brightness_offset_in_lbp(patch: np.ndarray):
    brighter = np.clip(patch.astype(int) + 10, 0, 255).astype(np.uint8)
    np.testing.assert_allclose(
        texture_features(brighter)[20:], texture_features(patch)[20:], atol=0.02
    )
