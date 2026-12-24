"""Summaries for the data-leakage experiment (E4): split by sample vs split by image.

The fold metrics file holds one row per (model, scheme, label set, repeat, fold). Both
schemes use the same split seeds and number of folds (pre-registered E4: "same seeds, 15
folds"), but fold k of one scheme does not hold the same images as fold k of the other, so
folds are not paired: the inflation of a model is the difference between its mean macro-F1
with an image-level split and with a sample-grouped split. Mean ± std are across folds:
fold-to-fold variability, not a confidence interval.
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

GROUPED = "grouped"
IMAGE = "image"
SCHEMES = (GROUPED, IMAGE)


@dataclass(frozen=True)
class LeakageSummary:
    """Macro-F1 of one model under both split schemes.

    Attributes:
        model: Model identifier as written in the fold metrics file.
        grouped: Per-fold macro-F1 with the sample-grouped split, ordered by (repeat, fold).
        image: Per-fold macro-F1 with the image-level split, ordered by (repeat, fold). Not
            paired with ``grouped``: the two schemes partition the images differently.
    """

    model: str
    grouped: tuple[float, ...]
    image: tuple[float, ...]

    @property
    def grouped_mean(self) -> float:
        """Mean macro-F1 across folds with the sample-grouped split."""
        return statistics.fmean(self.grouped)

    @property
    def grouped_std(self) -> float:
        """Sample standard deviation across folds with the sample-grouped split."""
        return statistics.stdev(self.grouped)

    @property
    def image_mean(self) -> float:
        """Mean macro-F1 across folds with the image-level split."""
        return statistics.fmean(self.image)

    @property
    def image_std(self) -> float:
        """Sample standard deviation across folds with the image-level split."""
        return statistics.stdev(self.image)

    @property
    def inflation(self) -> float:
        """Mean macro-F1 gained by splitting by image instead of by sample."""
        return self.image_mean - self.grouped_mean


def load_leakage(
    path: Path, models: list[str], label_set: str = "five_class", metric: str = "macro_f1"
) -> list[LeakageSummary]:
    """Read per-fold scores for both schemes and check they cover the same repeats and folds.

    Args:
        path: Fold metrics CSV with columns ``model``, ``scheme``, ``label_set``, ``repeat``,
            ``fold`` and the metric.
        models: Models to read, in the order they should be returned.
        label_set: Label set to keep (``five_class`` or ``four_class``).
        metric: Metric column.

    Returns:
        One summary per model, in the order of ``models``.

    Raises:
        ValueError: If a model is missing a scheme, a (repeat, fold) appears twice, or the two
            schemes do not cover the same (repeat, fold) indices (same seeds, same number of
            folds).
    """
    scores: dict[tuple[str, str], dict[tuple[int, int], float]] = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["label_set"] != label_set or row["model"] not in models:
                continue
            if row["scheme"] not in SCHEMES:
                continue
            key = (int(row["repeat"]), int(row["fold"]))
            cell = scores[(row["model"], row["scheme"])]
            if key in cell:
                raise ValueError(f"duplicate fold {key} for {row['model']}/{row['scheme']}")
            cell[key] = float(row[metric])

    summaries = []
    for model in models:
        grouped, image = scores.get((model, GROUPED)), scores.get((model, IMAGE))
        if not grouped or not image:
            raise ValueError(f"{model}: both schemes are needed ({label_set})")
        if grouped.keys() != image.keys():
            raise ValueError(f"{model}: the schemes do not cover the same repeats and folds")
        folds = sorted(grouped)
        summaries.append(
            LeakageSummary(
                model=model,
                grouped=tuple(grouped[k] for k in folds),
                image=tuple(image[k] for k in folds),
            )
        )
    return summaries
