"""Tests for image-level metrics, calibration and summaries."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

from dferrite.eval.metrics import (
    aggregate_by_image,
    brier_score,
    classification_metrics,
    expected_calibration_error,
    fit_temperature,
    metrics_by_magnification,
    pooled_confusion,
    summarise_folds,
)


def test_aggregate_by_image_averages_patch_probabilities():
    files = np.array(["b", "a", "a"])
    logits = np.log(np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]]))
    out_files, probs = aggregate_by_image(files, logits)
    assert out_files.tolist() == ["a", "b"]
    np.testing.assert_allclose(probs, [[0.4, 0.6], [0.9, 0.1]])


def test_temperature_flattens_probabilities():
    _, sharp = aggregate_by_image(np.array(["a"]), np.array([[2.0, 0.0]]), 1.0)
    _, flat = aggregate_by_image(np.array(["a"]), np.array([[2.0, 0.0]]), 4.0)
    assert sharp[0, 0] > flat[0, 0] > 0.5


def test_classification_metrics_per_class_f1():
    m = classification_metrics(
        np.array(["a", "a", "b", "c"]), np.array(["a", "b", "b", "c"]), ["a", "b", "c"]
    )
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["balanced_accuracy"] == pytest.approx((0.5 + 1 + 1) / 3)
    assert m["f1[a]"] == pytest.approx(2 / 3)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)


def test_ece_and_brier_extremes():
    y = np.array([0, 1, 0])
    perfect = np.eye(2)[y]
    assert expected_calibration_error(perfect, y) == pytest.approx(0.0)
    assert brier_score(perfect, y) == pytest.approx(0.0)
    wrong = np.eye(2)[1 - y]
    assert expected_calibration_error(wrong, y) == pytest.approx(1.0)
    assert brier_score(wrong, y) == pytest.approx(2.0)


def test_fit_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(4000, 3)) * 1.5
    y = np.array([rng.choice(3, p=p) for p in softmax(z, axis=1)])
    files = np.array([f"img{i}" for i in range(len(y))])
    y_by_file = dict(zip(files, y, strict=True))
    assert fit_temperature(files, 2.0 * z, y_by_file) == pytest.approx(2.0, rel=0.15)


def test_metrics_by_magnification_skips_balanced_accuracy_for_single_class_ranges():
    table = metrics_by_magnification(
        np.array(["n", "n", "s", "p"]),
        np.array(["n", "s", "s", "s"]),
        np.array([50, 98, 2000, 2500]),
    )
    low = table.set_index("magnification_range").loc["<200x"]
    assert low["n_images"] == 2 and low["accuracy"] == pytest.approx(0.5)
    assert np.isnan(low["balanced_accuracy"])
    mid = table.set_index("magnification_range").loc["1000-3000x"]
    assert mid["balanced_accuracy"] == pytest.approx(0.5)


def test_summarise_folds_mean_std():
    df = pd.DataFrame(
        {"model": ["m"] * 3, "repeat": [0, 0, 1], "fold": [0, 1, 0], "macro_f1": [0.5, 0.7, 0.9]}
    )
    row = summarise_folds(df, ["model"]).iloc[0]
    assert row["macro_f1_mean"] == pytest.approx(0.7)
    assert row["macro_f1_std"] == pytest.approx(0.2)
    assert row["macro_f1_count"] == 3


def test_pooled_confusion_row_normalised_and_averaged_over_repeats():
    preds = pd.DataFrame(
        {
            "repeat": [0, 0, 1, 1],
            "y_true": ["a", "b", "a", "b"],
            "y_pred": ["a", "a", "b", "b"],
        }
    )
    cm = pooled_confusion(preds, ["a", "b"])
    np.testing.assert_allclose(cm.to_numpy(), [[0.5, 0.5], [0.5, 0.5]])
