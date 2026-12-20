"""Tests for the post-split patch grid."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from dferrite.data.config import CropSpec
from dferrite.data.patches import (
    build_patch_index,
    extract_patch,
    grid_origins,
    load_grayscale,
    patch_grid,
    usable_box,
)
from dferrite.data.splits import iter_folds, make_splits

UHCSDB_CROP = CropSpec(bottom=38)


@pytest.mark.parametrize(
    ("length", "size", "expected"),
    [(224, 224, [0]), (448, 224, [0, 224]), (484, 224, [0, 130, 260]), (645, 224, [0, 210, 421])],
)
def test_grid_origins(length: int, size: int, expected: list[int]):
    assert grid_origins(length, size) == expected


def test_grid_origins_rejects_small_regions():
    with pytest.raises(ValueError, match="smaller than the patch size"):
        grid_origins(100, 224)


def test_uhcsdb_grid_stays_out_of_the_data_bar_and_covers_the_rest():
    width, height = 645, 522
    corners = patch_grid(width, height, UHCSDB_CROP, 224)
    assert len(corners) == 9
    covered = np.zeros((height, width), dtype=bool)
    for x, y in corners:
        assert y + 224 <= 484, "a patch reaches into the SEM data bar"
        covered[y : y + 224, x : x + 224] = True
    assert covered[:484].all()
    assert not covered[484:].any()


def test_usable_box_rejects_crops_that_remove_everything():
    with pytest.raises(ValueError, match="leaves no area"):
        usable_box(100, 100, CropSpec(top=60, bottom=40))


def test_negative_crop_is_rejected():
    with pytest.raises(ValueError):
        CropSpec(bottom=-1)


@pytest.fixture
def toy_dataset(tmp_path: Path) -> tuple[pd.DataFrame, Path]:
    rows = []
    for s in range(6):
        for i in range(3):
            name = f"img/{s}_{i}.png"
            (tmp_path / "img").mkdir(exist_ok=True)
            Image.fromarray(np.full((300, 500), s * 10 + i, dtype=np.uint8)).save(tmp_path / name)
            rows.append(
                {"filename": name, "sample_id": f"s{s}", "label": "ab"[s % 2], "magnification": 1}
            )
    return pd.DataFrame(rows), tmp_path


def test_patches_inherit_image_metadata(toy_dataset):
    manifest, root = toy_dataset
    index = build_patch_index(manifest, root, crop=CropSpec(bottom=20), size=224)
    assert index["patch_id"].is_unique
    assert (index.groupby("filename").size() == 6).all()  # 3 columns x 2 rows on 500x280
    merged = index.merge(manifest, on="filename", suffixes=("", "_img"))
    assert (merged["sample_id"] == merged["sample_id_img"]).all()
    assert (merged["label"] == merged["label_img"]).all()


def test_no_sample_crosses_folds_at_patch_level(toy_dataset):
    manifest, root = toy_dataset
    index = build_patch_index(manifest, root, crop=CropSpec(), size=224)
    splits = make_splits(manifest, n_splits=3, seeds=(0, 1), schemes=("grouped",))
    for _, _, train, val in iter_folds(splits, "grouped"):
        train_patches = index[index["filename"].isin(train["filename"])]
        val_patches = index[index["filename"].isin(val["filename"])]
        assert len(train_patches) + len(val_patches) == len(index)
        assert set(train_patches["sample_id"]).isdisjoint(val_patches["sample_id"])


def test_extract_patch_and_load_grayscale(tmp_path: Path):
    path = tmp_path / "p.png"
    Image.fromarray(np.arange(300 * 400, dtype=np.uint32).reshape(300, 400) % 251).convert(
        "P"
    ).save(path)
    image = load_grayscale(path)
    assert image.dtype == np.uint8 and image.shape == (300, 400)
    assert extract_patch(image, 10, 20, 224).shape == (224, 224)
    with pytest.raises(ValueError, match="exceeds image"):
        extract_patch(image, 200, 0, 224)
