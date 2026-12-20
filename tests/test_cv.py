"""Tests for the nested CV runner, including a synthetic data-leakage check."""

import numpy as np
import pandas as pd
import pytest

from dferrite.data.splits import make_splits
from dferrite.models.linear import standardised_logreg
from dferrite.train.cv import FeatureSet, run_nested_cv

CLASSES = ["a", "b", "c"]
C_GRID = (0.1, 1.0)
PATCHES_PER_IMAGE = 3
DIM = 64  # high enough for a linear model to memorise 36 sample fingerprints


def _dataset(signal: float, fingerprint: float, seed: int = 0):
    """3 classes x 12 samples x 3 images x 3 patches, 64 features.

    Features = class signal + per-sample fingerprint + noise. With signal=0 the
    label is only learnable by memorising samples, i.e. through leakage.
    Samples are assigned to classes at random, so memorising one sample does not
    reveal the class of another.
    """
    rng = np.random.default_rng(seed)
    class_centres = rng.normal(size=(3, DIM))
    rows, X, images = [], [], []
    for s in range(36):
        label = CLASSES[s % 3]
        fp = rng.normal(size=DIM) * fingerprint
        for i in range(3):
            name = f"s{s}_i{i}.png"
            images.append(
                {"filename": name, "label": label, "sample_id": f"s{s}", "magnification": 1000}
            )
            for _ in range(PATCHES_PER_IMAGE):
                X.append(signal * class_centres[s % 3] + fp + rng.normal(size=DIM) * 0.5)
                rows.append(name)
    return np.array(X), np.array(rows), pd.DataFrame(images)


@pytest.fixture(scope="module")
def separable():
    X, rows, images = _dataset(signal=3.0, fingerprint=0.0)
    splits = make_splits(images, n_splits=3, seeds=(0, 1))
    fs = FeatureSet("toy", X, rows, standardised_logreg)
    return fs, images, splits


def test_separable_data_is_learned(separable):
    fs, images, splits = separable
    result = run_nested_cv(fs, images, splits, scheme="grouped", classes=CLASSES, c_grid=C_GRID)
    assert result.fold_metrics["macro_f1"].mean() > 0.95
    assert len(result.fold_metrics) == 6
    assert set(result.fold_metrics["C"]) <= set(C_GRID)
    assert (result.fold_metrics["temperature"] > 0).all()
    assert {"patch_macro_f1", "ece_calibrated", "f1[a]"} <= set(result.fold_metrics.columns)


def test_every_image_predicted_once_per_repeat(separable):
    fs, images, splits = separable
    result = run_nested_cv(fs, images, splits, scheme="grouped", classes=CLASSES, c_grid=C_GRID)
    counts = result.predictions.groupby(["repeat", "filename"]).size()
    assert (counts == 1).all() and len(counts) == 2 * len(images)
    probs = result.predictions[[f"p[{c}]" for c in CLASSES]].to_numpy()
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)


def test_label_subset_drops_other_classes(separable):
    fs, images, splits = separable
    result = run_nested_cv(fs, images, splits, scheme="grouped", classes=["a", "b"], c_grid=C_GRID)
    assert set(result.predictions["y_true"]) == {"a", "b"}
    assert set(result.predictions["y_pred"]) <= {"a", "b"}


def test_grouped_scheme_does_not_leak_but_image_scheme_does():
    """Only per-sample fingerprints carry information: grouped CV must stay near chance."""
    X, rows, images = _dataset(signal=0.0, fingerprint=3.0, seed=1)
    splits = make_splits(images, n_splits=3, seeds=(0,))
    fs = FeatureSet("leak", X, rows, standardised_logreg)
    grouped = run_nested_cv(fs, images, splits, scheme="grouped", classes=CLASSES, c_grid=C_GRID)
    leaky = run_nested_cv(fs, images, splits, scheme="image", classes=CLASSES, c_grid=C_GRID)
    assert grouped.fold_metrics["macro_f1"].mean() < 0.5
    assert leaky.fold_metrics["macro_f1"].mean() > 0.85


def test_parallel_matches_serial(separable):
    fs, images, splits = separable
    serial = run_nested_cv(fs, images, splits, scheme="grouped", classes=CLASSES, c_grid=C_GRID)
    parallel = run_nested_cv(
        fs, images, splits, scheme="grouped", classes=CLASSES, c_grid=C_GRID, n_jobs=2
    )
    pd.testing.assert_frame_equal(serial.fold_metrics, parallel.fold_metrics)


def test_final_probe_uses_all_images_and_the_grid(separable):
    from dferrite.train.cv import fit_final_probe

    fs, images, _ = separable
    probe = fit_final_probe(fs, images, classes=CLASSES, c_grid=C_GRID, seed=0)
    assert probe.C in C_GRID
    assert probe.temperature > 0
    assert probe.n_images == len(images)
    assert probe.n_rows == len(fs.X)
    assert set(probe.inner_scores) == set(C_GRID)
    assert list(probe.model.classes_) == sorted(CLASSES)
    again = fit_final_probe(fs, images, classes=CLASSES, c_grid=C_GRID, seed=0)
    np.testing.assert_array_equal(probe.model[-1].coef_, again.model[-1].coef_)


def test_final_probe_drops_other_classes(separable):
    from dferrite.train.cv import fit_final_probe

    fs, images, _ = separable
    probe = fit_final_probe(fs, images, classes=["a", "b"], c_grid=C_GRID)
    assert probe.n_images == (images["label"] != "c").sum()
    assert list(probe.model.classes_) == ["a", "b"]
