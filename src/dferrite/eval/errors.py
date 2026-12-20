"""Error analysis and artefact checks on out-of-fold predictions (Phase 3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

INTENSITY_PERCENTILES = (1, 5, 25, 50, 75, 95, 99)


def per_sample_errors(predictions: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Error rate per sample over all its out-of-fold predictions (images x repeats).

    Args:
        predictions: Rows with ``filename``, ``y_true``, ``y_pred`` (any number of repeats).
        manifest: Rows with ``filename``, ``sample_id``, ``magnification``.

    Returns:
        One row per sample, sorted by decreasing error rate: its labels (a sample can hold
        images of several classes), number of images,
        predictions, errors, error rate, median magnification and most frequent wrong class.
    """
    info = manifest.set_index("filename")[["sample_id", "magnification"]]
    frame = predictions.join(info, on="filename")
    frame["error"] = frame["y_true"] != frame["y_pred"]

    def summarise(group: pd.DataFrame) -> pd.Series:
        wrong = group.loc[group["error"], "y_pred"]
        return pd.Series(
            {
                "labels": ", ".join(sorted(group["y_true"].unique())),
                "n_images": group["filename"].nunique(),
                "n_predictions": len(group),
                "n_errors": int(group["error"].sum()),
                "error_rate": float(group["error"].mean()),
                "median_magnification": float(group["magnification"].median()),
                "most_common_wrong": wrong.mode().iloc[0] if len(wrong) else "",
            }
        )

    out = frame.groupby("sample_id").apply(summarise, include_groups=False)
    return out.sort_values(["error_rate", "n_errors"], ascending=False).reset_index()


def error_concentration(
    per_sample: pd.DataFrame, ks: Sequence[int] = (1, 3, 5)
) -> dict[str, float]:
    """Share of all errors made on the ``k`` samples with the most errors."""
    errors = per_sample["n_errors"].sort_values(ascending=False).to_numpy()
    total = errors.sum()
    return {f"top{k}_share": float(errors[:k].sum() / total) if total else 0.0 for k in ks}


def component_share(
    predictions: pd.DataFrame, components: Mapping[str, Sequence[str]]
) -> pd.DataFrame:
    """For mixed classes, the share of their errors predicted as one of their components."""
    rows = []
    for mixed, parts in components.items():
        wrong = predictions[(predictions["y_true"] == mixed) & (predictions["y_pred"] != mixed)]
        to_parts = wrong["y_pred"].isin(parts)
        rows.append(
            {
                "class": mixed,
                "components": " / ".join(parts),
                "n_errors": len(wrong),
                "share_to_components": float(to_parts.mean()) if len(wrong) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def recall_by_magnification(
    predictions: pd.DataFrame, magnification_range: Mapping[str, str], classes: Sequence[str]
) -> pd.DataFrame:
    """Recall per (class, magnification range), pooled per repeat then averaged over repeats."""
    frame = predictions.assign(range=predictions["filename"].map(magnification_range))
    frame["correct"] = frame["y_true"] == frame["y_pred"]
    per_repeat = (
        frame.groupby(["repeat", "y_true", "range"])["correct"].agg(["mean", "size"]).reset_index()
    )
    out = per_repeat.groupby(["y_true", "range"]).agg(
        recall=("mean", "mean"), n_images=("size", "mean")
    )
    out = out.reset_index().rename(columns={"y_true": "class"})
    out["class"] = pd.Categorical(out["class"], categories=list(classes), ordered=True)
    return out.sort_values(["class", "range"]).reset_index(drop=True)


def intensity_statistics(image: np.ndarray) -> np.ndarray:
    """Mean, std and fixed percentiles of a grayscale image (intensity-shortcut probe)."""
    values = image.astype(np.float64).ravel()
    return np.concatenate(
        [[values.mean(), values.std()], np.percentile(values, INTENSITY_PERCENTILES)]
    )


def intensity_feature_names() -> list[str]:
    """Names matching :func:`intensity_statistics`."""
    return ["mean", "std", *[f"p{p}" for p in INTENSITY_PERCENTILES]]


def band_mass(positive_map: np.ndarray, fraction: float = 0.10) -> dict[str, float]:
    """Share of a non-negative map's mass in the bottom/top/left/right bands of the image.

    A spatially uniform map gives ``fraction`` for every band.
    """
    m = np.nan_to_num(np.clip(positive_map, 0, None))
    total = m.sum()
    if total <= 0:
        return {k: float("nan") for k in ("bottom", "top", "left", "right")}
    h, w = m.shape
    bh, bw = max(1, round(h * fraction)), max(1, round(w * fraction))
    return {
        "bottom": float(m[-bh:].sum() / total),
        "top": float(m[:bh].sum() / total),
        "left": float(m[:, :bw].sum() / total),
        "right": float(m[:, -bw:].sum() / total),
    }


def cross_sample_duplicates(
    embeddings: np.ndarray, files: Sequence[str], samples: Sequence[str], threshold: float
) -> pd.DataFrame:
    """Pairs of images from different samples whose embedding cosine similarity >= threshold."""
    unit = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    sim = unit @ unit.T
    samples_arr = np.asarray(samples)
    i, j = np.triu_indices(len(files), k=1)
    keep = (sim[i, j] >= threshold) & (samples_arr[i] != samples_arr[j])
    files_arr = np.asarray(files)
    out = pd.DataFrame(
        {
            "file_a": files_arr[i[keep]],
            "sample_a": samples_arr[i[keep]],
            "file_b": files_arr[j[keep]],
            "sample_b": samples_arr[j[keep]],
            "cosine": sim[i[keep], j[keep]],
        }
    )
    return out.sort_values("cosine", ascending=False).reset_index(drop=True)


def nearest_similarity(
    embeddings: np.ndarray, samples: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Per image, the highest cosine similarity to another image of the same / another sample."""
    unit = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)
    s = np.asarray(samples)
    same = s[:, None] == s[None, :]
    within = np.where(same, sim, -np.inf).max(axis=1)
    across = np.where(~same, sim, -np.inf).max(axis=1)
    return within, across
