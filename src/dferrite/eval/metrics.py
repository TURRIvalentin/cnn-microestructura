"""Image-level classification metrics, calibration and cross-fold summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from dferrite.eval.stats import MAGNIFICATION_BIN_LABELS, magnification_bin


def aggregate_by_image(
    row_files: np.ndarray, logits: np.ndarray, temperature: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Average per-row (e.g. per-patch) softmax probabilities into per-image probabilities.

    Args:
        row_files: Image filename of every row.
        logits: Decision values, shape ``(n_rows, n_classes)``.
        temperature: Softmax temperature applied to the logits first.

    Returns:
        ``(filenames, probabilities)`` with one row per distinct image, sorted by filename.
    """
    probs = softmax(logits / temperature, axis=1)
    files, inverse = np.unique(row_files, return_inverse=True)
    sums = np.zeros((len(files), probs.shape[1]))
    np.add.at(sums, inverse, probs)
    counts = np.bincount(inverse, minlength=len(files))[:, None]
    return files, sums / counts


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]
) -> dict[str, float]:
    """Accuracy, balanced accuracy, macro-F1 and per-class F1 (``f1[<class>]``)."""
    per_class = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
    }
    metrics.update({f"f1[{c}]": float(v) for c, v in zip(classes, per_class, strict=True)})
    return {k: float(v) for k, v in metrics.items()}


def expected_calibration_error(probs: np.ndarray, y_index: np.ndarray, n_bins: int = 15) -> float:
    """Top-label expected calibration error with equal-width confidence bins."""
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_index).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def brier_score(probs: np.ndarray, y_index: np.ndarray) -> float:
    """Multiclass Brier score: mean over samples of the squared error summed over classes."""
    onehot = np.eye(probs.shape[1])[y_index]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def fit_temperature(row_files: np.ndarray, logits: np.ndarray, y_by_file: dict[str, int]) -> float:
    """Temperature minimising the image-level negative log-likelihood.

    Args:
        row_files: Image filename of every row.
        logits: Decision values per row.
        y_by_file: True class index of every image.

    Returns:
        The fitted temperature (searched on log scale in ``[e^-3, e^3]``).
    """

    def nll(log_t: float) -> float:
        files, probs = aggregate_by_image(row_files, logits, float(np.exp(log_t)))
        y = np.array([y_by_file[f] for f in files])
        return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None)).mean())

    result = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(result.x))


def metrics_by_magnification(
    y_true: np.ndarray, y_pred: np.ndarray, magnification: np.ndarray
) -> pd.DataFrame:
    """Per magnification range: images, classes present, accuracy, balanced accuracy.

    Balanced accuracy is reported only for ranges containing at least two classes.
    """
    bins = magnification_bin(pd.Series(magnification)).astype(str).to_numpy()
    rows = []
    for label in MAGNIFICATION_BIN_LABELS:
        mask = bins == label
        if not mask.any():
            continue
        n_classes = len(np.unique(y_true[mask]))
        rows.append(
            {
                "magnification_range": label,
                "n_images": int(mask.sum()),
                "n_classes": n_classes,
                "accuracy": accuracy_score(y_true[mask], y_pred[mask]),
                "balanced_accuracy": (
                    balanced_accuracy_score(y_true[mask], y_pred[mask])
                    if n_classes >= 2
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def summarise_folds(fold_metrics: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Mean, standard deviation (ddof=1) and fold count of every numeric metric per group.

    The standard deviation describes fold-to-fold variability; it is not a confidence interval.
    """
    value_cols = [
        c
        for c in fold_metrics.columns
        if c not in group_cols
        and c not in {"repeat", "fold"}
        and pd.api.types.is_numeric_dtype(fold_metrics[c])
    ]
    grouped = fold_metrics.groupby(group_cols)[value_cols]
    summary = grouped.agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def pooled_confusion(
    predictions: pd.DataFrame, classes: list[str], *, normalise: bool = True
) -> pd.DataFrame:
    """Out-of-fold confusion matrix: per repeat (each image once), then averaged over repeats.

    Args:
        predictions: Rows with ``repeat``, ``y_true`` and ``y_pred``.
        classes: Class order for rows (true) and columns (predicted).
        normalise: Row-normalise each repeat's matrix before averaging.

    Returns:
        Square table indexed by true class.
    """
    mats = []
    for _, rep in predictions.groupby("repeat"):
        m = confusion_matrix(rep["y_true"], rep["y_pred"], labels=classes).astype(float)
        if normalise:
            m = m / np.clip(m.sum(axis=1, keepdims=True), 1, None)
        mats.append(m)
    return pd.DataFrame(np.mean(mats, axis=0), index=classes, columns=classes)
