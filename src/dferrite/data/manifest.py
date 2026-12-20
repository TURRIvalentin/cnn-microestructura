"""The ``labels.csv`` manifest contract and its validation.

Any dataset enters the pipeline through a manifest with one row per image:

Required columns (no missing values):
    filename       image path relative to the image root (POSIX separators, no ``..``)
    label          target class
    sample_id      physical sample / processing condition; the grouping key for splits
    magnification  nominal magnification (positive number)
    source         dataset of origin

Optional columns (may be absent; values may be missing):
    um_per_px      physical pixel size in micrometres
    detector       SEM detector (e.g. ``SE``, ``BSE``)

Other columns are allowed and ignored by the pipeline (reported as warnings).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import pandas as pd

REQUIRED_COLUMNS: dict[str, str] = {
    "filename": "string",
    "label": "string",
    "sample_id": "string",
    "magnification": "number",
    "source": "string",
}
OPTIONAL_COLUMNS: dict[str, str] = {
    "um_per_px": "number",
    "detector": "string",
}
STRING_COLUMNS = [c for c, t in {**REQUIRED_COLUMNS, **OPTIONAL_COLUMNS}.items() if t == "string"]


class ManifestError(ValueError):
    """Raised when a manifest violates the contract."""


@dataclass
class ValidationReport:
    """Outcome of :func:`validate_manifest`."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when there are no errors (warnings are allowed)."""
        return not self.errors

    def raise_if_failed(self) -> None:
        """Raise :class:`ManifestError` listing every error, if any."""
        if self.errors:
            raise ManifestError("invalid manifest:\n  - " + "\n  - ".join(self.errors))


def read_manifest(path: Path) -> pd.DataFrame:
    """Read a manifest CSV keeping identifiers as strings (``sample_id`` "007" stays "007")."""
    return pd.read_csv(path, dtype={c: "string" for c in STRING_COLUMNS})


def _is_safe_relative(name: str) -> bool:
    if "\\" in name:
        return False
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts and ":" not in path.parts[0]


def validate_manifest(
    df: pd.DataFrame,
    *,
    image_root: Path | None = None,
    classes: tuple[str, ...] | None = None,
    min_samples_per_class: int | None = None,
) -> ValidationReport:
    """Check a manifest against the contract.

    Args:
        df: Manifest table.
        image_root: If given, every ``filename`` must exist under it.
        classes: If given, labels must belong to this set and every class must occur.
        min_samples_per_class: If given, each class needs at least this many distinct
            ``sample_id`` values (grouped k-fold CV needs at least k).

    Returns:
        A report with every error and warning found (validation does not stop early).
    """
    report = ValidationReport()

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        report.errors.append(f"missing required columns: {missing}")
        return report
    extra = sorted(set(df.columns) - set(REQUIRED_COLUMNS) - set(OPTIONAL_COLUMNS))
    if extra:
        report.warnings.append(f"extra columns ignored by the pipeline: {extra}")
    if df.empty:
        report.errors.append("manifest has no rows")
        return report

    for col, kind in {**REQUIRED_COLUMNS, **OPTIONAL_COLUMNS}.items():
        if col not in df.columns:
            continue
        values = df[col]
        if kind == "string":
            empty = values.isna() | (values.astype("string").str.strip() == "")
            if col in REQUIRED_COLUMNS and empty.any():
                report.errors.append(f"{col}: {int(empty.sum())} missing/empty values")
        else:
            numeric = pd.to_numeric(values, errors="coerce")
            bad_type = values.notna() & numeric.isna()
            if bad_type.any():
                report.errors.append(f"{col}: {int(bad_type.sum())} non-numeric values")
            if col in REQUIRED_COLUMNS and values.isna().any():
                report.errors.append(f"{col}: {int(values.isna().sum())} missing values")
            if (numeric <= 0).any():
                report.errors.append(f"{col}: {int((numeric <= 0).sum())} non-positive values")

    filenames = df["filename"].dropna().astype(str)
    dupes = filenames[filenames.duplicated()]
    if not dupes.empty:
        report.errors.append(f"filename: {len(dupes)} duplicates, e.g. {dupes.iloc[0]!r}")
    unsafe = filenames[~filenames.map(_is_safe_relative)]
    if not unsafe.empty:
        report.errors.append(
            f"filename: {len(unsafe)} not relative POSIX paths inside the image root, "
            f"e.g. {unsafe.iloc[0]!r}"
        )
    elif image_root is not None:
        absent = [f for f in filenames if not (image_root / f).is_file()]
        if absent:
            report.errors.append(f"filename: {len(absent)} files not found, e.g. {absent[0]!r}")

    sources_per_sample = df.dropna(subset=["sample_id"]).groupby("sample_id")["source"].nunique()
    shared = sources_per_sample[sources_per_sample > 1]
    if not shared.empty:
        report.errors.append(
            f"sample_id: {len(shared)} ids appear in several sources; namespace them per source"
        )

    if classes is not None:
        unknown = sorted(set(df["label"].dropna()) - set(classes))
        if unknown:
            report.errors.append(f"label: values not in configured classes: {unknown}")
        absent_classes = sorted(set(classes) - set(df["label"].dropna()))
        if absent_classes:
            report.errors.append(f"label: configured classes with no images: {absent_classes}")

    if min_samples_per_class is not None:
        n_samples = df.groupby("label")["sample_id"].nunique()
        small = n_samples[n_samples < min_samples_per_class]
        if not small.empty:
            report.errors.append(
                f"classes with fewer than {min_samples_per_class} samples: {small.to_dict()}"
            )

    return report
