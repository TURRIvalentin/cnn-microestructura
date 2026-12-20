"""Tests for patch iteration and the feature cache."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from dferrite.models.features import (
    compute_patchwise,
    iter_patch_batches,
    load_features,
    save_features,
)


@pytest.fixture
def dataset(tmp_path: Path) -> tuple[pd.DataFrame, Path]:
    rows = []
    for i in range(3):
        Image.fromarray(np.full((10, 20), i * 50, np.uint8)).save(tmp_path / f"im{i}.png")
        rows += [{"filename": f"im{i}.png", "x": x, "y": 0, "size": 10} for x in (0, 10)]
    return pd.DataFrame(rows), tmp_path


def test_batches_follow_patch_index_order(dataset):
    index, root = dataset
    batches = list(iter_patch_batches(index, root, batch_size=4))
    assert [len(b) for b in batches] == [4, 2]
    means = np.concatenate([b.reshape(len(b), -1).mean(axis=1) for b in batches])
    np.testing.assert_allclose(means, [0, 0, 50, 50, 100, 100])


def test_compute_patchwise_aligns_with_index(dataset):
    index, root = dataset
    feats = compute_patchwise(index, root, lambda p: np.array([p.mean()]), n_jobs=2)
    np.testing.assert_allclose(feats[:, 0], [0, 0, 50, 50, 100, 100])


def test_cache_round_trip_and_index_guard(dataset, tmp_path: Path):
    index, _ = dataset
    path = tmp_path / "cache" / "feat"
    save_features(path, np.arange(12.0).reshape(6, 2), index, model="toy")
    np.testing.assert_array_equal(load_features(path, index), np.arange(12.0).reshape(6, 2))
    other = index.assign(x=index["x"] + 1)
    with pytest.raises(ValueError, match="different patch index"):
        load_features(path, other)
