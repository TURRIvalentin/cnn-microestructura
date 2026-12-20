"""Leakage tests for repeated cross-validation splits."""

import numpy as np
import pandas as pd
import pytest

from dferrite.data.splits import (
    SPLIT_COLUMNS,
    assign_folds,
    fold_composition,
    group_overlaps,
    iter_folds,
    make_splits,
)

N_SPLITS = 5
SEEDS = (0, 1, 2)


@pytest.fixture(scope="module")
def manifest() -> pd.DataFrame:
    """Imbalanced toy manifest: 3 classes, unequal samples and images per sample."""
    rng = np.random.default_rng(0)
    rows = []
    for label, n_samples in [("a", 20), ("b", 10), ("c", 6)]:
        for s in range(n_samples):
            for i in range(int(rng.integers(1, 12))):
                rows.append(
                    {"filename": f"{label}/{s}/{i}.png", "label": label, "sample_id": f"{label}{s}"}
                )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def splits(manifest: pd.DataFrame) -> pd.DataFrame:
    return make_splits(manifest, n_splits=N_SPLITS, seeds=SEEDS)


def test_table_shape(manifest: pd.DataFrame, splits: pd.DataFrame):
    assert list(splits.columns) == SPLIT_COLUMNS
    assert len(splits) == len(manifest) * len(SEEDS) * 2
    assert set(splits["fold"]) == set(range(N_SPLITS))


def test_every_image_is_validated_exactly_once_per_repeat(splits: pd.DataFrame):
    counts = splits.groupby(["scheme", "repeat", "filename"]).size()
    assert (counts == 1).all()


def test_grouped_scheme_has_no_sample_overlap(splits: pd.DataFrame):
    assert group_overlaps(splits, "grouped") == 0
    for _, _, train, val in iter_folds(splits, "grouped"):
        assert set(train["sample_id"]).isdisjoint(val["sample_id"])
        assert set(train["filename"]).isdisjoint(val["filename"])


def test_each_sample_lives_in_a_single_fold(splits: pd.DataFrame):
    grouped = splits[splits["scheme"] == "grouped"]
    assert (grouped.groupby(["repeat", "sample_id"])["fold"].nunique() == 1).all()


def test_image_scheme_does_leak_samples(splits: pd.DataFrame):
    """Sanity check: the overlap detector must catch the leaky scheme."""
    assert group_overlaps(splits, "image") > 0


def test_repeats_differ_and_are_reproducible(manifest: pd.DataFrame, splits: pd.DataFrame):
    grouped = splits[splits["scheme"] == "grouped"]
    by_repeat = [g["fold"].to_numpy() for _, g in grouped.groupby("repeat")]
    assert not np.array_equal(by_repeat[0], by_repeat[1])
    again = make_splits(manifest, n_splits=N_SPLITS, seeds=SEEDS)
    pd.testing.assert_frame_equal(splits, again)


@pytest.fixture(scope="module")
def mixed_manifest() -> pd.DataFrame:
    """Samples that mix classes in distinct proportions, as in UHCSDB.

    Regression fixture: scikit-learn's StratifiedGroupKFold returns the same folds
    for every seed on data like this.
    """
    rng = np.random.default_rng(1)
    rows = []
    for s in range(30):
        for i in range(int(rng.integers(3, 15))):
            label = rng.choice(["a", "b", "c"], p=rng.dirichlet([1, 1, 1]) if i == 0 else None)
            rows.append({"filename": f"{s}/{i}.png", "label": str(label), "sample_id": f"s{s}"})
    return pd.DataFrame(rows)


def test_seeds_change_grouped_folds_when_samples_mix_classes(mixed_manifest: pd.DataFrame):
    splits = make_splits(mixed_manifest, n_splits=N_SPLITS, seeds=SEEDS, schemes=("grouped",))
    assert group_overlaps(splits, "grouped") == 0
    by_repeat = [g["fold"].to_numpy() for _, g in splits.groupby("repeat")]
    # Fold labels are arbitrary, so compare the partitions (which samples share a fold).
    partitions = [
        frozenset(frozenset(g["sample_id"]) for _, g in rep.groupby("fold"))
        for _, rep in splits.groupby("repeat")
    ]
    assert len(set(partitions)) == len(SEEDS), "every seed must give a different partition"
    assert all(len(np.unique(f)) == N_SPLITS for f in by_repeat)


def test_too_few_groups_raises():
    df = pd.DataFrame({"filename": ["x", "y"], "label": ["a", "a"], "sample_id": ["s1", "s2"]})
    with pytest.raises(ValueError, match="cannot fill"):
        assign_folds(df, n_splits=3, seed=0)


def test_every_class_in_every_validation_fold(splits: pd.DataFrame):
    composition = fold_composition(splits, "grouped")
    assert (composition > 0).all().all()


def test_inner_folds_on_a_training_subset_stay_grouped(splits: pd.DataFrame):
    """Nested CV for tuning: inner folds of an outer train set are grouped too."""
    _, _, train, _ = next(iter_folds(splits, "grouped"))
    train = train.reset_index(drop=True)
    inner = assign_folds(train, n_splits=3, seed=123)
    for k in range(3):
        inner_val = set(train.loc[inner == k, "sample_id"])
        inner_train = set(train.loc[inner != k, "sample_id"])
        assert inner_val.isdisjoint(inner_train)


def test_unknown_scheme_raises(manifest: pd.DataFrame):
    with pytest.raises(ValueError, match="unknown scheme"):
        assign_folds(manifest, n_splits=3, seed=0, scheme="random")  # type: ignore[arg-type]
