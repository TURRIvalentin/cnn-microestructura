"""Tests for the E9 scale perturbation."""

import numpy as np
import pytest

from dferrite.data.config import CropSpec
from dferrite.eval.scale import rescale_usable, scaled_patches

UHCSDB_CROP = CropSpec(bottom=38)


def _image() -> np.ndarray:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(522, 645), dtype=np.uint8)
    image[-38:] = 255  # data bar
    return image


def test_native_scale_is_the_usable_area():
    image = _image()
    region = rescale_usable(image, UHCSDB_CROP, 1.0)
    assert region.shape == (484, 645)
    np.testing.assert_array_equal(region, image[:484])


@pytest.mark.parametrize(
    ("scale", "shape", "n_patches"),
    [(0.75, (363, 484), 6), (1.0, (484, 645), 9), (1.25, (605, 806), 12)],
)
def test_rescaled_grid(scale: float, shape: tuple[int, int], n_patches: int):
    image = _image()
    assert rescale_usable(image, UHCSDB_CROP, scale).shape == shape
    patches = scaled_patches(image, UHCSDB_CROP, scale, 224)
    assert patches.shape == (n_patches, 224, 224)
    assert patches.dtype == np.uint8


def test_data_bar_never_enters_rescaled_patches():
    image = np.zeros((522, 645), dtype=np.uint8)
    image[-38:] = 255
    for scale in (0.75, 1.25):
        assert scaled_patches(image, UHCSDB_CROP, scale, 224).max() == 0


def test_downscale_is_antialiased():
    # A one-pixel checkerboard averages out to mid-grey when antialiased.
    image = np.indices((522, 645)).sum(axis=0) % 2 * 255
    region = rescale_usable(image.astype(np.uint8), UHCSDB_CROP, 0.5)
    assert abs(float(region[10:-10, 10:-10].mean()) - 127.5) < 10
    assert region[10:-10, 10:-10].std() < 20


def test_rejects_non_positive_scale():
    with pytest.raises(ValueError, match="positive"):
        rescale_usable(_image(), UHCSDB_CROP, 0.0)
