"""Translate the UHCSDB metadata database into the generic manifest contract.

The database is opened read-only, and an SQLite authorizer denies every read of
the ``user`` table (contributor names and emails), so no code path can leak it.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PERSONAL_DATA_TABLES = frozenset({"user"})
_UNIT_TO_UM = {"um": 1.0, "µm": 1.0, "nm": 1e-3}


def _deny_personal_tables(
    action: int, arg1: str | None, arg2: str | None, db_name: str | None, trigger: str | None
) -> int:
    if action == sqlite3.SQLITE_READ and arg1 in PERSONAL_DATA_TABLES:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def connect_read_only(db_path: Path) -> sqlite3.Connection:
    """Open the UHCSDB database read-only, with reads of personal-data tables denied.

    Args:
        db_path: Path to ``microstructures.sqlite``.

    Returns:
        A connection that cannot write and cannot read the ``user`` table.
    """
    if not db_path.is_file():
        raise FileNotFoundError(db_path)
    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")
    conn.set_authorizer(_deny_personal_tables)
    return conn


def read_micrographs(conn: sqlite3.Connection) -> pd.DataFrame:
    """Read the non-personal micrograph metadata (no contributor fields)."""
    return pd.read_sql_query(
        "SELECT micrograph_id, path, micron_bar, micron_bar_units, micron_bar_px, "
        "magnification, detector, sample_key, primary_microconstituent "
        "FROM micrograph ORDER BY micrograph_id",
        conn,
    )


def parse_magnification(values: pd.Series) -> pd.Series:
    """Parse free-text magnifications such as ``"1964X"`` or ``"98x"`` into floats."""
    text = values.astype("string").str.strip().str.rstrip("xX")
    return pd.to_numeric(text, errors="coerce").astype("float64")


def pixel_size_um(micrographs: pd.DataFrame) -> pd.Series:
    """Physical pixel size (µm/px) from the scale-bar length, unit and pixel span."""
    factor = micrographs["micron_bar_units"].map(_UNIT_TO_UM)
    return micrographs["micron_bar"] * factor / micrographs["micron_bar_px"]


@dataclass(frozen=True)
class ManifestBuild:
    """Result of :func:`build_manifest`."""

    manifest: pd.DataFrame
    exclusions: pd.DataFrame
    calibration: float
    n_magnification_imputed: int


def build_manifest(
    micrographs: pd.DataFrame,
    *,
    classes: tuple[str, ...],
    source: str = "uhcsdb",
    image_subdir: str = "micrographs",
) -> ManifestBuild:
    """Build the manifest and a per-class exclusion report.

    Steps: drop micrographs without ``sample_key`` (they cannot be grouped
    without risking leakage), keep only ``classes``, compute ``um_per_px`` and
    fill missing magnifications as ``calibration / um_per_px``, where
    ``calibration`` is the median of ``magnification * um_per_px`` over images
    that have both.

    Args:
        micrographs: Output of :func:`read_micrographs`.
        classes: Classes to keep.
        source: Value of the ``source`` column.
        image_subdir: Folder of the images, relative to the image root.

    Returns:
        The manifest, the exclusion counts per original class, the calibration
        constant and the number of imputed magnifications.
    """
    df = micrographs.copy()
    df["label"] = df["primary_microconstituent"].astype("string").str.strip()
    df["um_per_px"] = pixel_size_um(df)
    df["mag_parsed"] = parse_magnification(df["magnification"])

    both = df["mag_parsed"].notna() & df["um_per_px"].notna()
    calibration = float(np.median(df.loc[both, "mag_parsed"] * df.loc[both, "um_per_px"]))

    has_sample = df["sample_key"].notna()
    in_classes = df["label"].isin(classes)
    exclusions = (
        pd.DataFrame(
            {
                "label": df["label"],
                "total": 1,
                "no_sample_id": ~has_sample,
                "excluded_class": has_sample & ~in_classes,
                "kept": has_sample & in_classes,
            }
        )
        .groupby("label")
        .sum()
        .astype(int)
        .sort_values("total", ascending=False)
    )

    kept = df[has_sample & in_classes].copy()
    imputed = kept["mag_parsed"].isna()
    kept.loc[imputed, "mag_parsed"] = calibration / kept.loc[imputed, "um_per_px"]

    manifest = pd.DataFrame(
        {
            "filename": image_subdir + "/" + kept["path"].astype(str),
            "label": kept["label"],
            "sample_id": source + "-" + kept["sample_key"].astype(int).astype(str),
            "magnification": kept["mag_parsed"].round().astype(int),
            "source": source,
            "um_per_px": kept["um_per_px"].round(6),
            "detector": kept["detector"].astype("string").str.strip().replace("", pd.NA),
        }
    ).reset_index(drop=True)
    return ManifestBuild(manifest, exclusions, calibration, int(imputed.sum()))
