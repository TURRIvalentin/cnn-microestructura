"""Repeated cross-validation splits, grouped by sample (correct) or by image (leaky).

Evaluation protocol: repeated stratified k-fold CV over **all** samples, with
no held-out test set. ``scheme="grouped"`` keeps every ``sample_id`` inside a
single fold; ``scheme="image"`` ignores samples and exists only for the
data-leakage experiment.

The splits table has one row per (image, scheme, repeat) and the validation
fold index of that image: in fold ``k`` of a repeat, images with ``fold == k``
are validation and all others are training.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

Scheme = Literal["grouped", "image"]
SPLIT_COLUMNS = ["filename", "sample_id", "label", "scheme", "repeat", "seed", "fold"]
_MISSING_CLASS_PENALTY = 1.0


def _stratification_cost(fold_counts: np.ndarray, class_totals: np.ndarray) -> float:
    """Mean over classes of the std across folds of each fold's share of the class."""
    return float(np.std(fold_counts / class_totals, axis=0).mean())


def _greedy_assignment(
    group_counts: np.ndarray, n_splits: int, rng: np.random.Generator
) -> np.ndarray:
    """Assign groups to folds greedily, visiting groups in a random order."""
    n_groups, n_classes = group_counts.shape
    shares = group_counts / group_counts.sum(axis=0)  # each group's share of every class
    fold_shares = np.zeros((n_splits, n_classes))
    fold_counts = np.zeros((n_splits, n_classes))
    group_fold = np.empty(n_groups, dtype=int)
    for g in rng.permutation(n_groups):
        # Cost of adding group g to each fold k, vectorised over k via sums and sums
        # of squares: only row k of the (fold x class) share matrix changes.
        d = shares[g]
        s1 = fold_shares.sum(axis=0) + d
        s2 = (fold_shares**2).sum(axis=0) - fold_shares**2 + (fold_shares + d) ** 2
        var = np.maximum(s2 / n_splits - (s1 / n_splits) ** 2, 0.0)
        costs = np.sqrt(var).mean(axis=1)
        sizes = fold_counts.sum(axis=1)
        # Lowest cost; ties broken by the smaller fold, then at random.
        candidates = np.flatnonzero(np.isclose(costs, costs.min()))
        candidates = candidates[sizes[candidates] == sizes[candidates].min()]
        k = int(rng.choice(candidates))
        fold_counts[k] += group_counts[g]
        fold_shares[k] += d
        group_fold[g] = k
    return group_fold


def stratified_group_folds(
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int,
    seed: int,
    n_trials: int = 200,
) -> np.ndarray:
    """Stratified group k-fold whose result actually depends on the seed.

    scikit-learn's ``StratifiedGroupKFold(shuffle=True)`` sorts groups by the
    spread of their class distribution and only uses the shuffle to break ties,
    so when groups mix classes (as UHCSDB samples do) every seed yields the same
    folds. Here each trial visits groups in a random order with the same greedy
    criterion, and the best of ``n_trials`` is kept. Folds missing a class that
    has at least ``n_splits`` groups are penalised.

    Args:
        labels: Class label per row.
        groups: Group id per row.
        n_splits: Number of folds.
        seed: Seed of the random generator.
        n_trials: Random visiting orders to try.

    Returns:
        Fold index per row.
    """
    group_ids, group_index = np.unique(groups, return_inverse=True)
    class_ids, class_index = np.unique(labels, return_inverse=True)
    if len(group_ids) < n_splits:
        raise ValueError(f"{len(group_ids)} groups cannot fill {n_splits} folds")
    group_counts = np.zeros((len(group_ids), len(class_ids)))
    np.add.at(group_counts, (group_index, class_index), 1)
    class_totals = group_counts.sum(axis=0)
    coverable = (group_counts > 0).sum(axis=0) >= n_splits

    rng = np.random.default_rng(seed)
    best_fold, best_cost = None, np.inf
    for _ in range(n_trials):
        group_fold = _greedy_assignment(group_counts, n_splits, rng)
        fold_counts = np.zeros((n_splits, len(class_ids)))
        np.add.at(fold_counts, group_fold, group_counts)
        missing = int(((fold_counts == 0) & coverable).sum())
        if (fold_counts.sum(axis=1) == 0).any():
            continue
        cost = _stratification_cost(fold_counts, class_totals) + _MISSING_CLASS_PENALTY * missing
        if cost < best_cost:
            best_fold, best_cost = group_fold, cost
    if best_fold is None:
        raise RuntimeError("no valid grouped assignment found")
    return best_fold[group_index]


def assign_folds(
    df: pd.DataFrame,
    *,
    n_splits: int,
    seed: int,
    scheme: Scheme = "grouped",
    group_col: str = "sample_id",
    label_col: str = "label",
) -> np.ndarray:
    """Return the validation fold index of every row of ``df``.

    Args:
        df: Table with label and group columns (e.g. a manifest or a training subset).
        n_splits: Number of folds.
        seed: Shuffling seed.
        scheme: ``"grouped"`` (:func:`stratified_group_folds`) or ``"image"``
            (scikit-learn ``StratifiedKFold``, which ignores groups).
        group_col: Grouping column for the grouped scheme.
        label_col: Stratification column.

    Returns:
        Integer array of fold indices aligned with ``df``.
    """
    labels = df[label_col].to_numpy()
    if scheme == "grouped":
        return stratified_group_folds(
            labels, df[group_col].to_numpy(), n_splits=n_splits, seed=seed
        )
    if scheme == "image":
        folds = np.full(len(df), -1, dtype=int)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for k, (_, val_idx) in enumerate(cv.split(df, labels)):
            folds[val_idx] = k
        return folds
    raise ValueError(f"unknown scheme {scheme!r}")


def make_splits(
    manifest: pd.DataFrame,
    *,
    n_splits: int,
    seeds: tuple[int, ...],
    schemes: tuple[Scheme, ...] = ("grouped", "image"),
) -> pd.DataFrame:
    """Build the repeated-CV splits table for every scheme and seed.

    Args:
        manifest: Validated manifest.
        n_splits: Folds per repetition.
        seeds: One seed per repetition.
        schemes: Split schemes to generate.

    Returns:
        Long table with columns :data:`SPLIT_COLUMNS`.
    """
    base = manifest[["filename", "sample_id", "label"]].reset_index(drop=True)
    parts = []
    for scheme in schemes:
        for repeat, seed in enumerate(seeds):
            folds = assign_folds(base, n_splits=n_splits, seed=seed, scheme=scheme)
            parts.append(base.assign(scheme=scheme, repeat=repeat, seed=seed, fold=folds))
    return pd.concat(parts, ignore_index=True)[SPLIT_COLUMNS]


def iter_folds(
    splits: pd.DataFrame, scheme: Scheme = "grouped"
) -> Iterator[tuple[int, int, pd.DataFrame, pd.DataFrame]]:
    """Yield ``(repeat, fold, train, val)`` for every fold of a scheme."""
    table = splits[splits["scheme"] == scheme]
    for repeat, rep_table in table.groupby("repeat", sort=True):
        for fold in sorted(rep_table["fold"].unique()):
            is_val = rep_table["fold"] == fold
            yield int(repeat), int(fold), rep_table[~is_val], rep_table[is_val]


def group_overlaps(splits: pd.DataFrame, scheme: Scheme, group_col: str = "sample_id") -> int:
    """Count (fold, group) pairs where a group appears in both train and validation."""
    overlaps = 0
    for _, _, train, val in iter_folds(splits, scheme):
        overlaps += len(set(train[group_col]) & set(val[group_col]))
    return overlaps


def fold_composition(splits: pd.DataFrame, scheme: Scheme = "grouped") -> pd.DataFrame:
    """Validation images per class for every (repeat, fold)."""
    table = splits[splits["scheme"] == scheme]
    return pd.crosstab([table["repeat"], table["fold"]], table["label"])
