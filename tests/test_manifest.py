"""Tests for the manifest contract and validator."""

from pathlib import Path

import pandas as pd
import pytest

from dferrite.data.manifest import (
    ManifestError,
    read_manifest,
    validate_manifest,
)


def _manifest(n_per_class: int = 2, classes=("a", "b"), samples_per_class: int = 2) -> pd.DataFrame:
    rows = []
    for c in classes:
        for i in range(n_per_class):
            rows.append(
                {
                    "filename": f"img/{c}_{i}.png",
                    "label": c,
                    "sample_id": f"s-{c}-{i % samples_per_class}",
                    "magnification": 1000,
                    "source": "toy",
                }
            )
    return pd.DataFrame(rows)


def test_valid_manifest_passes():
    report = validate_manifest(_manifest(), classes=("a", "b"), min_samples_per_class=2)
    assert report.ok, report.errors
    assert report.warnings == []


def test_optional_columns_may_be_absent_or_missing():
    df = _manifest().assign(um_per_px=[0.1, None, 0.2, 0.3], detector=["SE", None, "BSE", "SE"])
    assert validate_manifest(df).ok


def test_missing_required_column_is_an_error():
    report = validate_manifest(_manifest().drop(columns="sample_id"))
    assert not report.ok
    assert "sample_id" in report.errors[0]


@pytest.mark.parametrize("column", ["filename", "label", "sample_id", "source", "magnification"])
def test_missing_values_in_required_columns_are_errors(column: str):
    df = _manifest()
    df.loc[0, column] = None
    report = validate_manifest(df)
    assert any(e.startswith(column) for e in report.errors), report.errors


def test_non_positive_and_non_numeric_magnification():
    df = _manifest().astype({"magnification": object})
    df.loc[0, "magnification"] = 0
    df.loc[1, "magnification"] = "98X"
    errors = " ".join(validate_manifest(df).errors)
    assert "non-positive" in errors
    assert "non-numeric" in errors


def test_extra_columns_are_warnings_not_errors():
    report = validate_manifest(_manifest().assign(notes="x"))
    assert report.ok
    assert "notes" in report.warnings[0]


def test_duplicate_filenames():
    df = _manifest()
    df.loc[1, "filename"] = df.loc[0, "filename"]
    assert any("duplicates" in e for e in validate_manifest(df).errors)


@pytest.mark.parametrize("bad", ["../escape.png", "/abs/img.png", "C:/img.png", "img\\win.png"])
def test_unsafe_filenames(bad: str):
    df = _manifest()
    df.loc[0, "filename"] = bad
    assert any("relative POSIX" in e for e in validate_manifest(df).errors)


def test_files_must_exist_under_image_root(tmp_path: Path):
    df = _manifest()
    for name in df["filename"][1:]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    errors = validate_manifest(df, image_root=tmp_path).errors
    assert errors == [f"filename: 1 files not found, e.g. {df['filename'][0]!r}"]


def test_sample_id_shared_across_sources_is_an_error():
    df = _manifest(n_per_class=4)  # each sample_id has two rows
    df.loc[0, "source"] = "other"
    assert any("several sources" in e for e in validate_manifest(df).errors)


def test_unknown_and_absent_classes():
    errors = " ".join(validate_manifest(_manifest(), classes=("a", "c")).errors)
    assert "not in configured classes: ['b']" in errors
    assert "with no images: ['c']" in errors


def test_min_samples_per_class():
    df = _manifest(n_per_class=4, samples_per_class=1)
    report = validate_manifest(df, min_samples_per_class=2)
    assert any("fewer than 2 samples" in e for e in report.errors)


def test_raise_if_failed_lists_all_errors():
    df = _manifest()
    df.loc[0, "label"] = None
    df.loc[1, "filename"] = "../x.png"
    with pytest.raises(ManifestError) as exc:
        validate_manifest(df).raise_if_failed()
    assert "label" in str(exc.value) and "filename" in str(exc.value)


def test_read_manifest_keeps_ids_as_strings(tmp_path: Path):
    path = tmp_path / "labels.csv"
    _manifest().assign(sample_id="007").to_csv(path, index=False)
    assert read_manifest(path)["sample_id"].iloc[0] == "007"
