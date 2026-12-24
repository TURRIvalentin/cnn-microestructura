"""Tests for the E4 leakage summaries (dferrite.eval.leakage)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from dferrite.eval.leakage import load_leakage

FOLD_METRICS = Path(__file__).resolve().parents[1] / "docs/results/phase2/fold_metrics.csv"
MODELS = ["mag_only", "texture", "resnet18", "efficientnet_b0", "convnext_tiny"]

# Phase 2 report, E4 table (five classes): grouped mean, image mean, inflation.
REPORTED = {
    "mag_only": (0.498, 0.511, 0.012),
    "texture": (0.553, 0.737, 0.183),
    "resnet18": (0.752, 0.896, 0.143),
    "efficientnet_b0": (0.717, 0.890, 0.173),
    "convnext_tiny": (0.748, 0.900, 0.152),
}

FIELDS = ["model", "scheme", "label_set", "repeat", "fold", "macro_f1"]


def _write(path: Path, rows: list[tuple]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    return path


def test_committed_results_match_the_reported_e4_table():
    summaries = load_leakage(FOLD_METRICS, MODELS)
    assert [s.model for s in summaries] == MODELS
    for s in summaries:
        assert len(s.grouped) == len(s.image) == 15
        grouped, image, inflation = REPORTED[s.model]
        assert s.grouped_mean == pytest.approx(grouped, abs=5e-4)
        assert s.image_mean == pytest.approx(image, abs=5e-4)
        assert s.inflation == pytest.approx(inflation, abs=5e-4)


def test_inflation_is_the_difference_of_means(tmp_path: Path):
    rows = [("m", "grouped", "five_class", 0, k, v) for k, v in enumerate([0.5, 0.7])]
    rows += [("m", "image", "five_class", 0, k, v) for k, v in enumerate([0.9, 0.9])]
    rows += [("m", "grouped", "four_class", 0, 0, 0.0)]  # other label set: ignored
    (s,) = load_leakage(_write(tmp_path / "f.csv", rows), ["m"])
    assert s.grouped == (0.5, 0.7)
    assert s.inflation == pytest.approx(0.3)


def test_missing_scheme_is_rejected(tmp_path: Path):
    rows = [("m", "grouped", "five_class", 0, 0, 0.5)]
    with pytest.raises(ValueError, match="both schemes"):
        load_leakage(_write(tmp_path / "f.csv", rows), ["m"])


def test_schemes_must_cover_the_same_repeats_and_folds(tmp_path: Path):
    rows = [("m", "grouped", "five_class", 0, 0, 0.5), ("m", "image", "five_class", 1, 0, 0.9)]
    with pytest.raises(ValueError, match="same repeats and folds"):
        load_leakage(_write(tmp_path / "f.csv", rows), ["m"])


def test_duplicate_fold_is_rejected(tmp_path: Path):
    rows = [("m", "grouped", "five_class", 0, 0, 0.5)] * 2 + [
        ("m", "image", "five_class", 0, 0, 0.9)
    ]
    with pytest.raises(ValueError, match="duplicate"):
        load_leakage(_write(tmp_path / "f.csv", rows), ["m"])
