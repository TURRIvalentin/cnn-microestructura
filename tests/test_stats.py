"""Tests for association statistics and magnification ranges."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats.contingency import association

from dferrite.eval.stats import MAGNIFICATION_BIN_LABELS, cramers_v, magnification_bin


def test_perfect_association_is_one():
    table = np.diag([50, 30, 20])
    assert cramers_v(table, bias_correction=False) == pytest.approx(1.0)
    assert cramers_v(table) == pytest.approx(1.0, abs=0.02)


def test_independence_is_zero():
    table = np.outer([10, 20, 30], [1, 2, 3, 4])  # rank one -> independent
    assert cramers_v(table, bias_correction=False) == pytest.approx(0.0)
    assert cramers_v(table) == pytest.approx(0.0)


def test_uncorrected_matches_scipy():
    rng = np.random.default_rng(0)
    table = rng.integers(1, 40, size=(5, 4))
    assert cramers_v(table, bias_correction=False) == pytest.approx(
        association(table, method="cramer")
    )


def test_correction_lowers_spurious_association_in_sparse_tables():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 5, 200)
    noise = rng.integers(0, 30, 200)  # independent of labels, many sparse columns
    table = pd.crosstab(labels, noise)
    assert cramers_v(table) < cramers_v(table, bias_correction=False)


def test_empty_rows_and_columns_are_ignored():
    table = np.array([[10, 0, 0], [0, 10, 0], [0, 0, 0]])
    assert cramers_v(table, bias_correction=False) == pytest.approx(1.0)


def test_degenerate_table_is_nan():
    assert np.isnan(cramers_v(np.array([[5, 5]])))


def test_magnification_bins_edges():
    bins = magnification_bin(pd.Series([49, 199, 200, 999, 1000, 9999, 10000, 63833]))
    assert bins.astype(str).tolist() == [
        "<200x",
        "<200x",
        "200-1000x",
        "200-1000x",
        "1000-3000x",
        "3000-10000x",
        ">=10000x",
        ">=10000x",
    ]
    assert list(bins.cat.categories) == list(MAGNIFICATION_BIN_LABELS)
