"""Tests for the Phase 3 error-analysis helpers."""

import numpy as np
import pandas as pd
import pytest

from dferrite.eval.errors import (
    band_mass,
    component_share,
    cross_sample_duplicates,
    error_concentration,
    intensity_feature_names,
    intensity_statistics,
    nearest_similarity,
    per_sample_errors,
    recall_by_magnification,
)

MANIFEST = pd.DataFrame(
    {
        "filename": ["a1", "a2", "b1", "c1"],
        "sample_id": ["A", "A", "B", "C"],
        "magnification": [100.0, 300.0, 1000.0, 5000.0],
    }
)
PREDS = pd.DataFrame(
    {
        "repeat": [0, 0, 0, 0, 1, 1, 1, 1],
        "filename": ["a1", "a2", "b1", "c1"] * 2,
        "y_true": ["x", "x", "y", "z"] * 2,
        "y_pred": ["x", "y", "y", "y", "y", "y", "y", "z"],
    }
)


def test_per_sample_errors():
    table = per_sample_errors(PREDS, MANIFEST).set_index("sample_id")
    assert table.loc["A", "n_errors"] == 3 and table.loc["A", "error_rate"] == pytest.approx(0.75)
    assert table.loc["A", "most_common_wrong"] == "y"
    assert table.loc["B", "n_errors"] == 0 and table.loc["B", "most_common_wrong"] == ""
    assert table.loc["C", "n_images"] == 1 and table.loc["C", "n_predictions"] == 2
    assert list(table.index)[0] == "A"
    assert table.loc["A", "labels"] == "x"


def test_per_sample_errors_lists_every_label_of_a_sample():
    manifest = MANIFEST.assign(sample_id=["A", "A", "A", "C"])
    table = per_sample_errors(PREDS, manifest).set_index("sample_id")
    assert table.loc["A", "labels"] == "x, y"


def test_error_concentration():
    table = per_sample_errors(PREDS, MANIFEST)
    shares = error_concentration(table, ks=(1, 2))
    assert shares == {"top1_share": pytest.approx(0.75), "top2_share": pytest.approx(1.0)}


def test_component_share():
    preds = pd.DataFrame({"y_true": ["m", "m", "m", "m"], "y_pred": ["m", "p", "q", "r"]})
    out = component_share(preds, {"m": ["p", "q"]})
    assert out.loc[0, "n_errors"] == 3
    assert out.loc[0, "share_to_components"] == pytest.approx(2 / 3)


def test_recall_by_magnification():
    ranges = {"a1": "lo", "a2": "lo", "b1": "hi", "c1": "hi"}
    out = recall_by_magnification(PREDS, ranges, ["x", "y", "z"]).set_index(["class", "range"])
    assert out.loc[("x", "lo"), "recall"] == pytest.approx(0.25)  # 1/2 and 0/2
    assert out.loc[("z", "hi"), "recall"] == pytest.approx(0.5)


def test_intensity_statistics():
    stats = intensity_statistics(np.arange(101, dtype=np.uint8).reshape(1, -1))
    assert len(stats) == len(intensity_feature_names())
    assert stats[0] == pytest.approx(50.0)
    assert stats[intensity_feature_names().index("p50")] == pytest.approx(50.0)


def test_band_mass_uniform_and_bottom_heavy():
    assert band_mass(np.ones((100, 100)))["bottom"] == pytest.approx(0.10)
    m = np.zeros((100, 100))
    m[-5:] = 1.0
    assert band_mass(m)["bottom"] == pytest.approx(1.0)
    assert np.isnan(band_mass(np.zeros((10, 10)))["top"])


def test_cross_sample_duplicates_ignore_same_sample():
    emb = np.array([[1.0, 0.0], [1.0, 0.01], [1.0, 0.0], [0.0, 1.0]])
    out = cross_sample_duplicates(emb, ["f0", "f1", "f2", "f3"], ["S", "S", "T", "U"], 0.99)
    pairs = {(r.file_a, r.file_b) for r in out.itertuples()}
    assert pairs == {("f0", "f2"), ("f1", "f2")}


def test_nearest_similarity():
    emb = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    within, across = nearest_similarity(emb, ["S", "S", "T"])
    assert within[0] == pytest.approx(1.0) and across[0] == pytest.approx(0.0)
    assert within[2] == -np.inf
