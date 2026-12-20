"""Nested cross-validation for the pre-registered linear models (E1-E6).

For every outer fold:
  1. the regularisation strength C is chosen in inner *grouped* 3-fold CV on the
     outer training images (inner metric: image-level macro-F1; ties -> smaller C);
  2. a softmax temperature is fitted on the inner out-of-fold predictions of that C;
  3. the model is refitted on the whole outer training set and applied to the
     outer validation images, whose rows (patches) are averaged per image.
The outer validation fold is never used for any choice.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from dferrite.data.splits import assign_folds, iter_folds
from dferrite.eval.metrics import (
    aggregate_by_image,
    brier_score,
    classification_metrics,
    expected_calibration_error,
    fit_temperature,
    metrics_by_magnification,
)

INNER_SPLITS = 3
_LOG_ZERO = -1e9


@dataclass(frozen=True)
class FeatureSet:
    """Feature rows (patches or images) with the image each row belongs to."""

    name: str
    X: np.ndarray
    row_files: np.ndarray
    model_factory: Callable[[float], Pipeline]

    @property
    def patch_level(self) -> bool:
        """True when several rows map to the same image."""
        return len(np.unique(self.row_files)) < len(self.row_files)


@dataclass
class CVResult:
    """Outputs of :func:`run_nested_cv`."""

    fold_metrics: pd.DataFrame
    predictions: pd.DataFrame
    magnification_metrics: pd.DataFrame


def inner_seed(split_seed: int, fold: int) -> int:
    """Seed for inner folds and model fitting in outer fold ``fold`` (pre-registered formula)."""
    return 1000 * split_seed + fold


def _log_proba(model: Pipeline, X: np.ndarray, classes: list[str]) -> np.ndarray:
    """Log-probabilities with columns in ``classes`` order (absent classes -> -inf-like)."""
    out = np.full((len(X), len(classes)), _LOG_ZERO)
    logp = model.predict_log_proba(X)
    for j, c in enumerate(model.classes_):
        out[:, classes.index(c)] = logp[:, j]
    return out


def _image_macro_f1(
    row_files: np.ndarray, logits: np.ndarray, y_by_file: dict[str, str], classes: list[str]
) -> float:
    files, probs = aggregate_by_image(row_files, logits)
    y_true = [y_by_file[f] for f in files]
    y_pred = [classes[i] for i in probs.argmax(axis=1)]
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


def _select_c(
    fs: FeatureSet,
    train_images: pd.DataFrame,
    train_rows: np.ndarray,
    y_rows: np.ndarray,
    classes: list[str],
    c_grid: tuple[float, ...],
    seed: int,
) -> tuple[float, float, dict[float, float]]:
    """Choose C by inner grouped CV and fit the temperature on its out-of-fold logits."""
    inner_fold_of_file = dict(
        zip(
            train_images["filename"],
            assign_folds(train_images.reset_index(drop=True), n_splits=INNER_SPLITS, seed=seed),
            strict=True,
        )
    )
    files = fs.row_files[train_rows]
    inner = np.array([inner_fold_of_file[f] for f in files])
    X = fs.X[train_rows]
    y_by_file = dict(zip(train_images["filename"], train_images["label"], strict=True))
    scores, oof_by_c = {}, {}
    for c in c_grid:
        oof = np.zeros((len(files), len(classes)))
        for k in range(INNER_SPLITS):
            fit, held = inner != k, inner == k
            model = fs.model_factory(c).fit(X[fit], y_rows[fit])
            oof[held] = _log_proba(model, X[held], classes)
        scores[c] = _image_macro_f1(files, oof, y_by_file, classes)
        oof_by_c[c] = oof
    best = max(c_grid, key=lambda c: (round(scores[c], 10), -c))  # ties -> smaller C
    y_index = {f: classes.index(y) for f, y in y_by_file.items()}
    temperature = fit_temperature(files, oof_by_c[best], y_index)
    return best, temperature, scores


def _run_fold(
    fs: FeatureSet,
    images: pd.DataFrame,
    train: pd.DataFrame,
    val: pd.DataFrame,
    classes: list[str],
    c_grid: tuple[float, ...],
    split_seed: int,
    repeat: int,
    fold: int,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    with threadpool_limits(1):
        seed = inner_seed(split_seed, fold)
        train_images = images[images["filename"].isin(train["filename"])]
        train_rows = np.isin(fs.row_files, train_images["filename"].to_numpy())
        val_rows = np.isin(fs.row_files, val["filename"].to_numpy())
        label_of = dict(zip(images["filename"], images["label"], strict=True))
        y_rows = np.array([label_of[f] for f in fs.row_files[train_rows]])

        best_c, temperature, inner_scores = _select_c(
            fs, train_images, train_rows, y_rows, classes, c_grid, seed
        )
        model = fs.model_factory(best_c).fit(fs.X[train_rows], y_rows)
        logits = _log_proba(model, fs.X[val_rows], classes)
        val_row_files = fs.row_files[val_rows]

        files, probs = aggregate_by_image(val_row_files, logits)
        _, probs_cal = aggregate_by_image(val_row_files, logits, temperature)
        y_true = np.array([label_of[f] for f in files])
        y_idx = np.array([classes.index(y) for y in y_true])
        y_pred = np.array([classes[i] for i in probs.argmax(axis=1)])

        metrics = classification_metrics(y_true, y_pred, classes)
        metrics.update(
            {
                "ece": expected_calibration_error(probs, y_idx),
                "brier": brier_score(probs, y_idx),
                "ece_calibrated": expected_calibration_error(probs_cal, y_idx),
                "brier_calibrated": brier_score(probs_cal, y_idx),
                "C": best_c,
                "temperature": temperature,
                "n_train_images": len(train_images),
                "n_val_images": len(files),
            }
        )
        if fs.patch_level:
            row_true = np.array([label_of[f] for f in val_row_files])
            row_pred = np.array([classes[i] for i in logits.argmax(axis=1)])
            patch = classification_metrics(row_true, row_pred, classes)
            metrics["patch_balanced_accuracy"] = patch["balanced_accuracy"]
            metrics["patch_macro_f1"] = patch["macro_f1"]
        metrics.update({f"inner_macro_f1[C={c}]": s for c, s in inner_scores.items()})
        metrics.update({"repeat": repeat, "fold": fold})

        mag_of = dict(zip(images["filename"], images["magnification"], strict=True))
        mags = np.array([mag_of[f] for f in files])
        mag_table = metrics_by_magnification(y_true, y_pred, mags).assign(repeat=repeat, fold=fold)

        preds = pd.DataFrame(
            {"repeat": repeat, "fold": fold, "filename": files, "y_true": y_true, "y_pred": y_pred}
        )
        for j, c in enumerate(classes):
            preds[f"p[{c}]"] = probs[:, j]
            preds[f"p_cal[{c}]"] = probs_cal[:, j]
        return metrics, preds, mag_table


@dataclass
class FinalProbe:
    """A probe fitted on every image with the E3 procedure (for deployment)."""

    model: Pipeline
    C: float
    temperature: float
    inner_scores: dict[float, float]
    n_images: int
    n_rows: int


def fit_final_probe(
    fs: FeatureSet,
    images: pd.DataFrame,
    *,
    classes: list[str],
    c_grid: tuple[float, ...],
    seed: int = 0,
) -> FinalProbe:
    """Apply the E3 procedure to all images: grouped CV for C and temperature, then refit.

    The same steps as one outer fold of :func:`run_nested_cv`, with every image as the
    training set. Performance must be quoted from the cross-validation, never from this fit.

    Args:
        fs: Features and model factory.
        images: Manifest rows; images of other classes are dropped.
        classes: Label set.
        c_grid: Candidate regularisation strengths.
        seed: Seed of the grouped 3-fold assignment used to choose C.

    Returns:
        The fitted probe with its C, temperature and inner-CV scores.
    """
    images = images[images["label"].isin(classes)].reset_index(drop=True)
    rows = np.isin(fs.row_files, images["filename"].to_numpy())
    label_of = dict(zip(images["filename"], images["label"], strict=True))
    y_rows = np.array([label_of[f] for f in fs.row_files[rows]])
    with threadpool_limits(1):
        best_c, temperature, scores = _select_c(fs, images, rows, y_rows, classes, c_grid, seed)
        model = fs.model_factory(best_c).fit(fs.X[rows], y_rows)
    return FinalProbe(model, best_c, temperature, scores, len(images), int(rows.sum()))


def run_nested_cv(
    fs: FeatureSet,
    images: pd.DataFrame,
    splits: pd.DataFrame,
    *,
    scheme: str,
    classes: list[str],
    c_grid: tuple[float, ...],
    n_jobs: int = 1,
) -> CVResult:
    """Run nested CV over every (repeat, fold) of ``scheme`` for images of ``classes``.

    Args:
        fs: Features and model factory.
        images: Manifest rows (``filename``, ``label``, ``sample_id``, ``magnification``).
        splits: Splits table (``dferrite.data.splits``).
        scheme: ``"grouped"`` or ``"image"`` (outer split only; inner tuning is always grouped).
        classes: Label set; images of other classes are dropped from training and evaluation.
        c_grid: Candidate regularisation strengths.
        n_jobs: Outer folds run in parallel (one BLAS thread each).

    Returns:
        Per-fold metrics, per-image out-of-fold predictions and per-magnification metrics.
    """
    images = images[images["label"].isin(classes)].reset_index(drop=True)
    keep = set(images["filename"])
    table = splits[(splits["scheme"] == scheme) & splits["filename"].isin(keep)]
    seed_of_repeat = table.groupby("repeat")["seed"].first().to_dict()
    jobs = [
        delayed(_run_fold)(fs, images, train, val, classes, c_grid, int(seed_of_repeat[r]), r, k)
        for r, k, train, val in iter_folds(table, scheme)  # type: ignore[arg-type]
    ]
    outputs = Parallel(n_jobs=n_jobs)(jobs)
    return CVResult(
        fold_metrics=pd.DataFrame([o[0] for o in outputs]),
        predictions=pd.concat([o[1] for o in outputs], ignore_index=True),
        magnification_metrics=pd.concat([o[2] for o in outputs], ignore_index=True),
    )
